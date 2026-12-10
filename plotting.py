# plotting.py
#
# All figures of the app, in two styles:
#   "paper"    - the style of the publication (GitLab paper_plots branch):
#                no axis ticks, slim rotated colourbars, no titles on ERA5 maps
#   "detailed" - titles, lat/lon ticks, labelled colourbars, region statistics
# Figures are returned as matplotlib Figures; fig_to_png() turns them into PNG
# bytes and closes them (the app displays and caches PNGs).

import io

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm  # noqa: E402

PLOT_STYLES = ("detailed", "paper")

# Colour map per quantity (as in the paper)
CMAPS = {
    "field": "viridis",
    "residual": "RdBu_r",
    "channel": "PuOr_r",
    "cosine": "PRGn",
    "pca": "BrBG_r",
    "correlation": "RdBu_r",
    "cluster": "tab20",
}

# Quantities whose colour scale is centred on zero
CENTRED = {"residual", "channel", "cosine", "pca", "correlation"}

REFERENCE_NODE_COUNT = 10242  # GraphCast small mesh; marker size s=10 as in the paper


def fig_to_png(fig, dpi=None):
    """Render a figure to PNG bytes and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi or fig.dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# =========================================================
# Building blocks
# =========================================================

def _new_map(figsize, dpi):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_global()
    return fig, ax


def _add_ticks(ax):
    ax.set_xticks(np.arange(-180, 181, 60), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-90, 91, 30), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=10)


def _style_colorbar_ticks(cbar, fontsize=12):
    cbar.ax.tick_params(labelsize=fontsize, pad=4)
    for tick in cbar.ax.get_yticklabels():
        tick.set_rotation(30)
        tick.set_ha("left")
        tick.set_va("center")


def _colorbar(fig, ax, mappable, *, centred, vmax=None, shrink=None, label=None, fontsize=12):
    kwargs = {"orientation": "vertical", "fraction": 0.03, "pad": 0.02}
    if shrink is not None:
        kwargs["shrink"] = shrink
    cbar = fig.colorbar(mappable, ax=ax, **kwargs)
    if centred and vmax:
        cbar.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])
    else:
        cbar.locator = mticker.MaxNLocator(4)
        cbar.update_ticks()
    _style_colorbar_ticks(cbar, fontsize)
    if label:
        cbar.set_label(label, fontsize=11)
    return cbar


def _draw_circle(ax, circle, inner_lw):
    """Region outline: white halo under a black line (as in the paper)."""
    if circle is None:
        return
    lats, lons = circle
    lons = np.where(np.asarray(lons) > 180, np.asarray(lons) - 360, lons)
    # break the line where it crosses the dateline
    lons = np.asarray(lons, dtype=float).copy()
    jumps = np.where(np.abs(np.diff(lons)) > 180)[0]
    lats = np.asarray(lats, dtype=float).copy()
    if len(jumps):
        lons = np.insert(lons, jumps + 1, np.nan)
        lats = np.insert(lats, jumps + 1, np.nan)
    ax.plot(lons, lats, color="white", linewidth=2, transform=ccrs.PlateCarree(), zorder=7)
    ax.plot(lons, lats, color="black", linewidth=inner_lw, transform=ccrs.PlateCarree(), zorder=8)


def _symmetric_vmax(values, vlim=None):
    if vlim is not None:
        return float(vlim)
    vmax = float(np.nanmax(np.abs(values))) if np.size(values) else 0.0
    return vmax if vmax > 0 and np.isfinite(vmax) else 1.0


def _regular_grid_image(data, lat, lon):
    """
    Arrange a regular lat/lon field for imshow on a PlateCarree map:
    longitudes rolled to [-180, 180), latitudes descending. Returns (image, extent).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lon_wrapped = (lon + 180) % 360 - 180
    order = np.argsort(lon_wrapped)
    data = np.asarray(data)[:, order]
    lon_sorted = lon_wrapped[order]
    if lat[0] < lat[-1]:
        data = data[::-1]
        lat = lat[::-1]
    dlon = abs(lon_sorted[1] - lon_sorted[0])
    dlat = abs(lat[1] - lat[0])
    extent = [lon_sorted[0] - dlon / 2, lon_sorted[-1] + dlon / 2, lat[-1] - dlat / 2, lat[0] + dlat / 2]
    return data, extent


def _region_stats_text(values, region_values):
    return (f"region: min {np.nanmin(region_values):.3g}, mean {np.nanmean(region_values):.3g}, "
            f"max {np.nanmax(region_values):.3g}")


# =========================================================
# Maps
# =========================================================

def plot_map(values, lat, lon, *, figsize=(11, 7), dpi=100, **kwargs):
    """Global map in its own figure; see draw_map for the arguments."""
    fig, ax = _new_map(figsize, dpi)
    draw_map(fig, ax, values, lat, lon, **kwargs)
    return fig


def draw_map(
    fig,
    ax,
    values,
    lat,
    lon,
    *,
    kind="field",
    style="detailed",
    title="",
    cbar_label=None,
    circle=None,
    vlim=None,
    region_nodes=None,
    track=None,
    highlight=None,
    categories=None,
    cbar_fontsize=12,
    marker_scale=1.0,
):
    """
    Global map of either
      - a regular lat/lon field: values (lat, lon), lat (nlat,), lon (nlon,)   [kind field/residual]
      - values at mesh nodes:    values (nodes,), lat (nodes,), lon (nodes,)   [channel/cosine/pca/...]

    kind:          quantity -> colour map and centring (see CMAPS / CENTRED)
    style:         "paper" or "detailed"
    circle:        (lats, lons) of the region outline
    vlim:          fixed colour limit (|max| for centred kinds, (vmin, vmax) otherwise)
    region_nodes:  indices of nodes in the region (detailed style: statistics)
    track:         (lats, lons) of a path to draw (feature tracking)
    highlight:     indices of nodes to emphasise (e.g. selected in an embedding)
    categories:    number of categories for kind="cluster"
    """
    paper = style == "paper"
    values = np.asarray(values)
    gridded = values.ndim == 2
    ax.set_global()
    cmap = plt.get_cmap(CMAPS.get(kind, "viridis"))
    centred = kind in CENTRED

    if gridded:
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        image, extent = _regular_grid_image(values, lat, lon)
        if centred:
            vmax = _symmetric_vmax(values, vlim)
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        else:
            vmax = None
            vmin_, vmax_ = vlim if vlim is not None else (np.nanmin(values), np.nanmax(values))
            norm = plt.Normalize(vmin=vmin_, vmax=vmax_)
        img = ax.imshow(image, extent=extent, origin="upper", cmap=cmap, norm=norm,
                        transform=ccrs.PlateCarree(), interpolation="nearest", zorder=1)
        if centred:
            mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            mappable.set_array([])
        else:
            mappable = img
        _colorbar(fig, ax, mappable, centred=centred, vmax=vmax, shrink=0.8,
                  label=None if paper else cbar_label, fontsize=cbar_fontsize)
        _draw_circle(ax, circle, inner_lw=1.5 if kind == "residual" else 1.25)
        region_values = None
    else:
        ax.coastlines(linewidth=0.6, zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=6)
        size = 10 * marker_scale * min(1.0, REFERENCE_NODE_COUNT / max(len(values), 1))
        if kind == "cluster":
            n_cat = categories or int(max(np.nanmax(values), 0)) + 1
            cmap = ListedColormap(cluster_colors(n_cat))
            norm = BoundaryNorm(np.arange(-0.5, n_cat + 0.5), n_cat)
            other = values < 0  # -1: noise (HDBSCAN), -2: not in the embedded sample
            ax.scatter(np.asarray(lon)[other], np.asarray(lat)[other], s=size * 0.5, c="#d0d0d0",
                       transform=ccrs.PlateCarree(), zorder=2)
            ax.scatter(np.asarray(lon)[~other], np.asarray(lat)[~other], s=size, c=values[~other], cmap=cmap,
                       norm=norm, transform=ccrs.PlateCarree(), zorder=3)
            cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax,
                                orientation="vertical", fraction=0.03, pad=0.02, ticks=np.arange(n_cat))
            _style_colorbar_ticks(cbar, cbar_fontsize)
            if not paper:
                cbar.set_label(cbar_label or "cluster", fontsize=11)
        else:
            if centred:
                vmax = _symmetric_vmax(values, vlim)
                norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            else:
                vmax = None
                vmin_, vmax_ = vlim if vlim is not None else (np.nanmin(values), np.nanmax(values))
                norm = plt.Normalize(vmin=vmin_, vmax=vmax_)
            colors = cmap(norm(values))
            colors[:, -1] = 1.0  # fully opaque
            ax.scatter(lon, lat, s=size, c=colors, transform=ccrs.PlateCarree(), zorder=3)
            mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            mappable.set_array([])
            _colorbar(fig, ax, mappable, centred=centred, vmax=vmax, label=None if paper else cbar_label,
                      fontsize=cbar_fontsize)
        if highlight is not None and len(highlight):
            ax.scatter(np.asarray(lon)[highlight], np.asarray(lat)[highlight], s=size * 2.5,
                       facecolors="none", edgecolors="black", linewidths=0.6,
                       transform=ccrs.PlateCarree(), zorder=9)
        _draw_circle(ax, circle, inner_lw=1.5)
        region_values = None if region_nodes is None or not len(region_nodes) else values[region_nodes]

    if track is not None:
        t_lats, t_lons = track
        ax.plot(t_lons, t_lats, color="black", linewidth=1.2, marker="o", markersize=3,
                transform=ccrs.Geodetic(), zorder=10)
        ax.plot(t_lons[0], t_lats[0], marker="*", markersize=10, color="gold",
                markeredgecolor="black", transform=ccrs.PlateCarree(), zorder=11)

    if paper:
        # paper_plots style: no ticks; ERA5 maps without title
        ax.set_title("" if gridded else title)
    else:
        _add_ticks(ax)
        ax.set_title(title)
        if region_values is not None and kind != "cluster":
            ax.text(0.01, 0.02, _region_stats_text(values, region_values), transform=ax.transAxes,
                    fontsize=9, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"}, zorder=12)
    return ax


# =========================================================
# Line plots and histograms
# =========================================================

def plot_lines(x, series, *, style="detailed", title="", xlabel="", ylabel="", colors=None,
               figsize=(7, 5), dpi=100, x_is_time=False, legend_title=None):
    """series: dict label -> y values."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    colors = colors or plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, y) in enumerate(series.items()):
        ax.plot(x, y, label=label, color=colors[i % len(colors)], linewidth=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if x_is_time:
        fig.autofmt_xdate()
    if style == "paper":
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, ncol=2, title=legend_title)
    else:
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, title=legend_title)
    fig.tight_layout()
    return fig


def plot_histograms(series, *, style="detailed", title="", xlabel="", ylabel="Density",
                    colors=None, figsize=(7, 5), dpi=100):
    """series: dict label -> values."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    colors = colors or plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, values) in enumerate(series.items()):
        ax.hist(values, density=True, alpha=0.55, color=colors[i % len(colors)], label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if style == "paper":
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, ncol=2)
    else:
        ax.set_title(title)
        ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# =========================================================
# Text page (PDF export)
# =========================================================

def text_page(lines, title=None):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4 portrait
    ax.axis("off")
    text = "\n".join(([title, ""] if title else []) + list(lines))
    ax.text(0.03, 0.97, text, va="top", ha="left", fontsize=11, family="monospace")
    return fig


def dataframe_page(df, title="", max_rows=30, fontsize=8):
    """Render a DataFrame as a figure (for the PDF export)."""
    df_show = df.head(max_rows)
    nrows, ncols = df_show.shape
    fig, ax = plt.subplots(figsize=(min(11.5, max(8.0, 1.4 * ncols)), min(11.0, 1.2 + 0.35 * (nrows + 1))))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11, pad=12)
    table = ax.table(cellText=df_show.values, colLabels=df_show.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.2)
    fig.tight_layout()
    return fig


# =========================================================
# Time series analysis plots
# =========================================================

def plot_heatmap(matrix, row_labels, col_labels, *, style="detailed", title="", cbar_label="",
                 cmap="viridis_r", figsize=(11, 4), dpi=100, annotate=True):
    """Matrix (rows x columns) as a heatmap, e.g. channel ranks over time."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    img = ax.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(range(len(row_labels)), labels=row_labels, fontsize=9)
    step = max(1, len(col_labels) // 12)
    ax.set_xticks(range(0, len(col_labels), step), labels=col_labels[::step], rotation=45, ha="right", fontsize=8)
    if annotate and matrix.size <= 600:
        for (r, c), v in np.ndenumerate(matrix):
            ax.text(c, r, f"{v:g}", ha="center", va="center", fontsize=7,
                    color="white" if v < np.nanmax(matrix) / 2 else "black")
    cbar = fig.colorbar(img, ax=ax, fraction=0.03, pad=0.02)
    if style != "paper":
        ax.set_title(title)
        cbar.set_label(cbar_label)
    fig.tight_layout()
    return fig


def plot_channel_scores(scores, highlight=(), *, style="detailed", title="", ylabel="", figsize=(11, 3.5),
                        dpi=100, color="#5E7F65", highlight_color="#8C6F5A"):
    """One value per channel (e.g. dynamic score), highlighted channels marked."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    channels = np.arange(len(scores))
    ax.bar(channels, scores, width=1.0, color=color, alpha=0.6)
    for ch in highlight:
        ax.bar(ch, scores[ch], width=3.0, color=highlight_color)
        ax.annotate(str(ch), (ch, scores[ch]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xlim(-1, len(scores))
    ax.set_xlabel("Latent channel")
    ax.set_ylabel(ylabel)
    if style == "paper":
        ax.spines[["top", "right"]].set_visible(False)
    else:
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# =========================================================
# Embeddings
# =========================================================

def cluster_colors(n):
    """Categorical colours shared by the maps and the embedding plots (tab20)."""
    return [matplotlib.colors.to_hex(c) for c in plt.get_cmap("tab20")(np.arange(n) % 20)]


def _scatter_embedding(ax, Y, labels, size):
    labels = np.asarray(labels)
    other = labels < 0
    ax.scatter(Y[other, 0], Y[other, 1], s=size * 0.6, c="#d0d0d0", linewidths=0)
    if (~other).any():
        n_cat = int(labels[~other].max()) + 1
        colors = np.array(cluster_colors(n_cat))[labels[~other]]
        ax.scatter(Y[~other, 0], Y[~other, 1], s=size, c=colors, linewidths=0)


def plot_embedding(Y, labels, *, style="detailed", title="", figsize=(6, 5), dpi=100):
    """2-D embedding coloured by cluster label (static version, e.g. for export)."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    _scatter_embedding(ax, Y, labels, size=max(1.0, 3000 / max(len(Y), 1)))
    if style == "paper":
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_title(title)
        ax.set_xlabel("embedding dimension 1")
        ax.set_ylabel("embedding dimension 2")
    fig.tight_layout()
    return fig


def plot_embedding_grid(results, labels, *, style="detailed", dpi=100):
    """results: dict method label -> (Y, subtitle). One panel per method, same cluster colours."""
    n = len(results)
    ncols = min(n, 2)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), dpi=dpi, squeeze=False)
    for ax, (name, (Y, subtitle)) in zip(axes.flat, results.items()):
        _scatter_embedding(ax, Y, labels, size=max(1.0, 3000 / max(len(Y), 1)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name if style == "paper" else f"{name}\n{subtitle}", fontsize=11)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# =========================================================
# Paper figure: multi-panel grid as in the publication
# =========================================================

def plot_paper_grid(panels, col_titles, row_labels, *, dpi=300, letters=True, panel_width=4.2, panel_height=2.4):
    """
    Multi-panel figure in the paper style (as Figs. 1-5 of the publication).

    panels:     list of rows; each row is a list of dicts with draw_map arguments
                ("values", "lat", "lon", "kind", optional "circle", "vlim", "track", "categories") or None
    col_titles: one title per column (shown above the top row)
    row_labels: one label per row (shown rotated on the left, e.g. the date)
    """
    n_rows, n_cols = len(panels), max(len(r) for r in panels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_width * n_cols, panel_height * n_rows), dpi=dpi,
                             subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False)
    letter = iter("abcdefghijklmnopqrstuvwxyz")
    for r, row in enumerate(panels):
        for c in range(n_cols):
            ax = axes[r, c]
            panel = row[c] if c < len(row) else None
            if panel is None:
                ax.axis("off")
                continue
            args = dict(panel)
            draw_map(fig, ax, args.pop("values"), args.pop("lat"), args.pop("lon"), style="paper", title="",
                     cbar_fontsize=7, marker_scale=(panel_width / 11) ** 2, **args)
            if letters:
                ax.text(0.0, 1.02, f"({next(letter)})", transform=ax.transAxes, fontsize=11, va="bottom")
            if r == 0 and c < len(col_titles):
                ax.set_title(col_titles[c], fontsize=13, pad=14)
            if c == 0 and r < len(row_labels):
                ax.text(-0.08, 0.5, row_labels[r], transform=ax.transAxes, rotation=90, fontsize=12,
                        va="center", ha="right")
    fig.subplots_adjust(wspace=0.22, hspace=0.2)
    return fig
