# views/series_tools.py
#
# Time-series analysis sections shared by the guided workflow and the channel
# explorer: ERA5 series, channel-ERA5 correlation,
# EOF-style PCA and feature tracking.

import numpy as np
import pandas as pd
import streamlit as st

from analysis import (
    COSINE_REFERENCES,
    eof_pca,
    era5_at_nodes,
    nearest_node,
    pc_summary,
    pca_loadings_table,
    pearson_over_time,
    reference_vector,
    track_feature,
    variable_ranking,
)
from data_loading import era5_to_mesh_index, load_era5_field, load_era5_series
from explanations import LOADINGS_CAPTION
from plotting import plot_lines, plot_map
from time_player import time_viewer
from ui_components import explain, series_vlim, show_figure, tip, viewer_hint

HOURS_BEFORE = 6
DEFAULT_RANKING_VARIABLES = [
    ("geopot", 500.0), ("temp", 850.0), ("u", 250.0), ("v", 250.0), ("qv", 850.0),
    ("pres_msl", None), ("t_2m", None), ("tot_prec_6h", None),
]
CORRELATE_WITH = {"field": "the variable at the forecast time", "residual": "its 6-hour change"}


def var_label(var, level):
    return var if level is None else f"{var} @ {level:g}"


def available_variable_options(era5_vars):
    """All (variable, level) pairs of the ERA5 data."""
    options = []
    for var, (ldim, levels) in era5_vars.items():
        if ldim is None:
            options.append((var, None))
        else:
            options.extend((var, float(lv)) for lv in levels)
    return options


# =========================================================
# ERA5 time series
# =========================================================

def era5_series(ctx, var, level, residual=True):
    """
    ERA5 at every series time ("flt"); with residual=True also 6 h earlier ("fit")
    and the 6-hour change ("residual"). Cached per variable (at most 4 kept).
    """
    ss = st.session_state
    cfg, series = ctx["model_cfg"], ctx["series"]
    times = series["times"]
    key = (series["id"], var, level)
    cache = ss.setdefault("_era5_series", {})
    label = var_label(var, level)

    def load(ts, what):
        bar = st.progress(0.0, text=f"Loading ERA5 {label} ({what})...")
        stack = load_era5_series(cfg, ts, var, level, progress=lambda d, n: bar.progress(
            d / n, text=f"Loading ERA5 {label} ({what})... {d}/{n}"))
        bar.empty()
        return stack

    if key not in cache:
        meta = load_era5_field(cfg, times[0], var, level)
        if len(cache) >= 4:  # keep memory bounded
            cache.pop(next(iter(cache)))
        cache[key] = {"flt": load(times, "forecast times"), "lat": meta["lat"], "lon": meta["lon"],
                      "units": meta["units"]}
    entry = cache[key]
    if residual and "residual" not in entry:
        fit_times = [t - pd.Timedelta(hours=HOURS_BEFORE) for t in times]
        pos = {t: i for i, t in enumerate(times)}
        missing = [t for t in fit_times if t not in pos]
        extra = load(missing, "6 h earlier") if missing else None
        extra_pos = {t: i for i, t in enumerate(missing)}
        entry["fit"] = np.stack([entry["flt"][pos[t]] if t in pos else extra[extra_pos[t]] for t in fit_times])
        entry["residual"] = entry["flt"] - entry["fit"]
    return entry


def era5_on_nodes(ctx, era, kind):
    """ERA5 series sampled at the mesh nodes: (times, nodes)."""
    lat_idx, lon_idx = era5_to_mesh_index(era["lat"], era["lon"], ctx["mesh_lat"], ctx["mesh_lon"])
    return era5_at_nodes(era["flt"] if kind == "field" else era["residual"], lat_idx, lon_idx)


def _pick_variable(era5_vars, key, default=("geopot", 500.0)):
    ss = st.session_state
    options = available_variable_options(era5_vars)
    if ss.get(key) not in options:
        ss[key] = default if default in options else options[0]
    return st.selectbox("Meteorological variable", options, format_func=lambda o: var_label(*o), key=key,
                        help=tip("variable"))


# =========================================================
# Channel-ERA5 correlation
# =========================================================

def correlation_section(ctx, channels, region=None, circle=None, key="corr", default_var=("geopot", 500.0)):
    """Correlation map of a channel with an ERA5 variable over time, plus a variable ranking."""
    ss = st.session_state
    style, series = ctx["style"], ctx["series"]
    latents = series["latents"]
    st.markdown("### Channel–ERA5 correlation")
    explain("series_correlation")
    if len(series["times"]) < 10:
        st.warning(f"Only {len(series['times'])} times are loaded – correlations need at least about 10 to be meaningful.")

    channels = [int(c) for c in channels]
    c1, c2, c3 = st.columns(3)
    if ss.get(f"{key}_channel") not in channels:
        ss[f"{key}_channel"] = channels[0]
    ch = c1.selectbox("Channel", channels, key=f"{key}_channel")
    with c2:
        var, level = _pick_variable(ss["era5_vars"], f"{key}_var", default_var)
    ss.setdefault(f"{key}_kind", "field")
    kind = c3.radio("Correlate with", list(CORRELATE_WITH), format_func=CORRELATE_WITH.get, key=f"{key}_kind")

    era = era5_series(ctx, var, level, residual=(kind == "residual"))
    r = pearson_over_time(latents[:, :, ch], era5_on_nodes(ctx, era, kind))
    show_figure(f"fig_series_{key}_map", (series["id"], ch, var, level, kind, style, circle is not None),
                lambda: plot_map(r, ctx["mesh_lat"], ctx["mesh_lon"], kind="correlation", style=style, vlim=1.0,
                                 title=f"Correlation over time: channel {ch} vs {CORRELATE_WITH[kind].replace('the variable', var_label(var, level))}",
                                 circle=circle, region_nodes=region, cbar_label="correlation r",
                                 figsize=ctx["figsize"], dpi=ctx["dpi"]),
                title=f"Correlation over time: channel {ch} vs ERA5 {var_label(var, level)}"
                      + (" (6-hour change)" if kind == "residual" else ""),
                meta={"Channel": ch, "Meteorological variable": f"ERA5 {var_label(var, level)}",
                      "Correlated with": CORRELATE_WITH[kind]})
    if region is not None and len(region):
        st.caption(f"Mean r in the region: {np.nanmean(r[region]):+.2f} · mean |r|: {np.nanmean(np.abs(r[region])):.2f}")

    st.markdown("**Which variable does each channel follow best?**")
    where = region if region is not None and len(region) else None
    if where is None:
        st.caption("Select a region (or click a point) to rank variables there.")
        return
    options = available_variable_options(ss["era5_vars"])
    defaults = [o for o in DEFAULT_RANKING_VARIABLES if o in options]
    candidates = st.multiselect("Variables to compare", options, default=defaults, key=f"{key}_candidates",
                                format_func=lambda o: var_label(*o))
    if st.button("Rank variables", key=f"{key}_rank_button") and candidates:
        lat_idx = lon_idx = None
        per_channel = {c: {} for c in channels}
        for i, (v, lv) in enumerate(candidates):
            era_v = era5_series(ctx, v, lv, residual=(kind == "residual"))
            if lat_idx is None:
                lat_idx, lon_idx = era5_to_mesh_index(era_v["lat"], era_v["lon"], ctx["mesh_lat"][where],
                                                      ctx["mesh_lon"][where])
            values = era5_at_nodes(era_v["flt"] if kind == "field" else era_v["residual"], lat_idx, lon_idx)
            for c in channels:
                per_channel[c][var_label(v, lv)] = values
        tables = {c: variable_ranking(latents[:, where, c], per_channel[c]) for c in channels}
        summary = pd.DataFrame({f"Ch {c}": t.set_index("Variable")["mean |r| in region"] for c, t in tables.items()})
        ss[f"{key}_ranking"] = (series["id"], tuple(where[:5]), kind, summary)
    ranking = ss.get(f"{key}_ranking")
    if ranking and ranking[0] == series["id"]:
        st.dataframe(ranking[3].style.format("{:.2f}").background_gradient(cmap="Greens", axis=None))
        st.caption(f"Mean |r| over the region between each channel and each variable "
                   f"({CORRELATE_WITH[ranking[2]]}). Higher = the channel follows that variable more closely.")


# =========================================================
# EOF-style PCA over time
# =========================================================

def eof_section(ctx, fit_nodes=None, circle=None, region=None, key="eof", where_meta=None, extra_panels=None):
    """
    PCA fitted on all selected times together (EOF analysis). The caller shows the section explanation.
    extra_panels: optional list of (panel, title) shown next to the PC maps in the date viewer,
    e.g. the meteorological field (a panel as accepted by time_viewer).
    """
    ss = st.session_state
    style, series = ctx["style"], ctx["series"]
    times, latents = series["times"], series["latents"]
    c1, c2 = st.columns([1, 3])
    ss.setdefault(f"{key}_n_pcs", 6)
    n_pcs = c1.number_input("Number of PCs (C)", 2, 64, step=1, key=f"{key}_n_pcs", help=tip("n_pcs"))
    where = "the region" if fit_nodes is not None else "all mesh nodes"
    c2.markdown(f"Fitted on **{where}** at all {len(times)} times (processor step {series['step']}).")

    signature = (series["id"], int(n_pcs), None if fit_nodes is None else tuple(fit_nodes))
    if st.button("Do PCA over time", key=f"{key}_button", type="primary"):
        samples = (latents if fit_nodes is None else latents[:, fit_nodes, :]).reshape(-1, latents.shape[-1])
        try:
            with st.spinner("Fitting PCA over all times..."):
                pca, scores, explained = eof_pca(samples, int(n_pcs), latents)
        except ValueError as err:
            st.error(str(err))
            return False
        ss[key] = {"signature": signature, "pca": pca, "scores": scores, "explained": explained,
                   "loadings": pca_loadings_table(pca)}
    result = ss.get(key)
    if not result or result["signature"][0] != series["id"]:
        return False
    if result["signature"] != signature:
        st.warning("Settings changed – press **Do PCA over time** again to update.")

    scores, pca = result["scores"], result["pca"]  # scores: (times, nodes, C)
    base_meta = {"PCA fitted on": f"{where}, all {len(times)} times, processor step {series['step']}",
                 "Number of PCs (C)": scores.shape[2], **(where_meta or {})}
    col_tab, col_line = st.columns([1, 2])
    col_tab.dataframe(result["explained"], hide_index=True)
    line_nodes = region if region is not None and len(region) else None
    with col_line:
        show_figure(f"fig_eof_{key}_lines", (result["signature"], style, line_nodes is not None), lambda: plot_lines(
            times, {f"PC{i}": (scores[:, line_nodes, i] if line_nodes is not None else scores[:, :, i]).mean(axis=1)
                    for i in range(scores.shape[2])},
            style=style, colors=ctx["colors"] + ["#35523A", "#CBB89D", "#4F6F57"], x_is_time=True,
            xlabel="Forecast time (UTC)", ylabel="mean PC score " + ("in region" if line_nodes is not None else "(globe)"),
            title="Strength of each pattern over time", figsize=(7.5, 3), dpi=ctx["dpi"]),
            title="PCA over time: strength of each pattern over time", meta=base_meta, width="content")

    pcs = list(range(scores.shape[2]))
    if ss.get(f"{key}_map_pc") not in pcs:
        ss[f"{key}_map_pc"] = 0
    pc = st.selectbox("PC shown on the map", pcs, format_func=lambda i: f"PC{i}", key=f"{key}_map_pc")
    vl = series_vlim(scores[:, :, pc], centred=True) if ss.get("series_fixed_scale", True) else None
    viewer_hint()
    panels = [lambda i: plot_map(
        scores[i, :, pc], ctx["mesh_lat"], ctx["mesh_lon"], kind="pca", style=style,
        title=f"PC{pc} · forecast {times[i]:%Y-%m-%d %H} UTC", circle=circle, region_nodes=region, vlim=vl,
        cbar_label="PC score", figsize=ctx["figsize"], dpi=ctx["dpi"])]
    titles = [f"PC{pc} (PCA over time)"]
    export = [(f"PC {pc} map over time (PCA over time)",
               {"Principal component": f"PC{pc}", **pc_summary(pca, pc), **base_meta})]
    for panel, title in extra_panels or []:
        panels.append(panel)
        titles.append(title)
        export.append(None)  # already offered in the PDF list by the viewer above
    time_viewer(f"tv_{key}", times, panels, (result["signature"], pc, style, vl, circle is not None),
                panel_titles=titles if extra_panels else None, export=export)
    st.markdown("**Channels that make up each principal component**")
    st.dataframe(result["loadings"], hide_index=True)
    st.caption(LOADINGS_CAPTION)
    return True


# =========================================================
# Feature tracking (cosine similarity over time)
# =========================================================

def tracking_section(ctx, region, center_lat, center_lon, circle, key="track", where_meta=None, top_channels=None):
    """
    Cosine similarity over time with optional feature tracking. The caller shows the section explanation.
    top_channels: the region's top channels, offered as an alternative to comparing all channels.
    """
    ss = st.session_state
    style, series = ctx["style"], ctx["series"]
    times, latents = series["times"], series["latents"]
    top = [int(c) for c in top_channels] if top_channels is not None else []
    channel_options = {"all": f"All {latents.shape[-1]} channels"}
    if top:
        channel_options["top"] = f"Only the region's top {len(top)} channels"

    c1, c2, c3 = st.columns([2, 1.6, 1.6])
    ss.setdefault("cosine_reference", "first")
    ref_mode = c1.radio("Reference vector (at the first time)", list(COSINE_REFERENCES),
                        format_func=COSINE_REFERENCES.get, key="cosine_reference", help=tip("cosine_ref"))
    if ss.get(f"{key}_channels") not in channel_options:
        ss[f"{key}_channels"] = "all"
    which = c2.radio("Channels compared", list(channel_options), format_func=channel_options.get,
                     key=f"{key}_channels", help=tip("cosine_channels"))
    ss.setdefault(f"{key}_show", True)
    show_track = c3.toggle("Track the feature", key=f"{key}_show", help=tip("track_feature"))
    ss.setdefault(f"{key}_radius", 10.0)
    search = c3.slider("Search radius per time step (degrees)", 1.0, 30.0, step=1.0, key=f"{key}_radius",
                       disabled=not show_track, help=tip("search_radius"))
    channels = top if which == "top" else None
    signature = (series["id"], tuple(region), ref_mode, float(search), which, tuple(channels or ()))

    if st.button("Compute similarity over time", key=f"{key}_button", type="primary"):
        center = nearest_node(ctx["mesh_lat"], ctx["mesh_lon"], center_lat, center_lon)
        ref = reference_vector(latents[0], region, ref_mode, center)
        data = latents if channels is None else latents[:, :, channels]
        if channels is not None:
            ref = ref[channels]
        # start where the reference comes from (the region's first node, or its centre)
        start = int(region[0]) if ref_mode == "first" else center
        with st.spinner("Computing the similarity at every time..."):
            result = track_feature(data, ctx["mesh_lat"], ctx["mesh_lon"], start, ref, search)
        ss[key] = {"signature": signature, **result}
    result = ss.get(key)
    if not result or result["signature"][0] != series["id"]:
        return False
    if result["signature"] != signature:
        st.warning("Settings changed – press **Compute similarity over time** again to update.")

    used = result["signature"]
    nodes = result["nodes"]
    t_lats, t_lons = ctx["mesh_lat"][nodes], ctx["mesh_lon"][nodes]
    meta = {"Reference vector": f"{COSINE_REFERENCES[used[2]]}, at the first time",
            "Channels compared": "all" if used[4] == "all" else ", ".join(map(str, used[5])),
            **({"Feature tracking": f"on, search radius {used[3]:g}° per time step"} if show_track else {}),
            **(where_meta or {})}
    viewer_hint()
    col_map, col_side = st.columns([3, 2])
    with col_map:
        time_viewer(f"tv_{key}", times, lambda i: plot_map(
            result["maps"][i], ctx["mesh_lat"], ctx["mesh_lon"], kind="cosine", style=style, vlim=1.0,
            title=f"Similarity to the region's first-time fingerprint · forecast {times[i]:%Y-%m-%d %H} UTC",
            circle=circle, track=(t_lats[: i + 1], t_lons[: i + 1]) if show_track else None,
            cbar_label="cosine similarity", figsize=ctx["figsize"], dpi=ctx["dpi"]),
            (used, style, circle is not None, show_track),
            caption="★ and black line: the tracked feature" if show_track else None,
            export=[("Cosine similarity over time" + (" with the feature track" if show_track else ""), meta)])
    with col_side:
        if not show_track:
            st.info("Switch on **Track the feature** to follow the most similar spot from time to time.")
            return True
        st.markdown("**Similarity of the tracked feature**")
        show_figure(f"fig_track_{key}_sim", (used, style), lambda: plot_lines(
            times, {"tracked feature": result["similarity"]}, style=style, colors=ctx["colors"], x_is_time=True,
            xlabel="Forecast time (UTC)", ylabel="cosine similarity", figsize=(6, 3), dpi=ctx["dpi"]),
            title="Feature tracking: similarity of the tracked feature over time", meta=meta)
        st.dataframe(pd.DataFrame({"Time (UTC)": [f"{t:%Y-%m-%d %H}" for t in times], "Lat": np.round(t_lats, 1),
                                   "Lon": np.round(t_lons, 1), "Similarity": np.round(result["similarity"], 2)}),
                     hide_index=True, height=250)
    return True
