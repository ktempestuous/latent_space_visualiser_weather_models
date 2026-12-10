# views/explorer.py
#
# Channel explorer, single forecast time: pick a latent channel and processor
# step, see it on the globe, click points to inspect them, and run PCA on the
# whole globe or on a clicked region.

import numpy as np
import pandas as pd
import streamlit as st

from analysis import fit_pca, geodesic_circle, nearest_node, node_top_channels, pca_loadings_table, top_channels
from data_loading import load_era5_field, load_latent_step, load_latents
from plotting import plot_histograms, plot_lines, plot_map
from ui_components import explain, map_picker, section, series_vlim, show_figure, time_viewer, tip
from views.embedding_view import embedding_section
from views.paper_figure import paper_figure_section, pc_title
from views.series_tools import correlation_section, eof_section, persistence_section

N_POINT_CHANNELS = 10


def status():
    ss = st.session_state
    return [
        ("Data", ss.get("era5_ready", False)),
        ("Channel map", ss.get("era5_ready", False)),
        ("PCA", ss.get("exp_pca_done", False)),
        ("Embedding & clusters", ss.get("exp_emb_done", False)),
    ]


def reset():
    ss = st.session_state
    ss["exp_pca_done"] = False
    ss["exp_emb_done"] = False
    ss.pop("exp_emb_state", None)
    ss.pop("exp_eof", None)


def _sync(src, dst):
    st.session_state[dst] = st.session_state[src]


def channel_controls(latent_dim, p_max, container=st, fixed_step=None):
    """Channel slider + number box (kept in sync) and processor step slider (unless fixed_step)."""
    ss = st.session_state
    ss.setdefault("exp_step", p_max)
    ss.setdefault("exp_ch_slider", 0)
    pending = ss.pop("exp_ch_pending", None)
    if pending is not None:
        ss["exp_ch_slider"] = pending
    ss["exp_ch_num"] = ss["exp_ch_slider"]

    c1, c2, c3 = container.columns([3, 1, 2])
    c1.slider("Latent channel", 0, latent_dim - 1, key="exp_ch_slider", on_change=_sync,
              args=("exp_ch_slider", "exp_ch_num"), help="Flick through the latent channels.")
    c2.number_input("Channel", 0, latent_dim - 1, key="exp_ch_num", on_change=_sync,
                    args=("exp_ch_num", "exp_ch_slider"), help="Type a channel number.")
    if fixed_step is not None:
        c3.markdown(f"Processor step **P = {fixed_step}**  \n(set in the sidebar before loading)")
        return int(ss["exp_ch_slider"]), int(fixed_step)
    c3.slider("Processor step (P)", 0, p_max, key="exp_step", help=tip("proc_step"))
    return int(ss["exp_ch_slider"]), int(ss["exp_step"])


def _point_table(df, channel):
    """Clickable table of channels; selecting a row shows that channel."""
    event = st.dataframe(df, hide_index=True, on_select="rerun", selection_mode="single-row",
                         key="exp_point_table", height=230)
    rows = event.selection.rows if event and event.selection else []
    if rows and int(df["Channel"].iloc[rows[0]]) != channel:
        st.session_state["exp_ch_pending"] = int(df["Channel"].iloc[rows[0]])
        st.rerun()


def _background_field(ctx):
    """Optional ERA5 field under the clickable map (chosen in the sidebar)."""
    ss = st.session_state
    st.sidebar.markdown("## Map settings")
    if not st.sidebar.toggle("Weather field on the clickable map", key="exp_bg_on", help=tip("show_field")):
        return None
    era5_vars = ss["era5_vars"]
    if ss.get("exp_bg_var") not in era5_vars:
        ss["exp_bg_var"] = "geopot" if "geopot" in era5_vars else next(iter(era5_vars))
    var = st.sidebar.selectbox("Variable", list(era5_vars), key="exp_bg_var", help=tip("variable"))
    ldim, levels = era5_vars[var]
    level = None
    if ldim is not None:
        levels = [float(v) for v in levels]
        if ss.get("exp_bg_level") not in levels:
            ss["exp_bg_level"] = 500.0 if 500.0 in levels else levels[0]
        level = st.sidebar.selectbox(f"{ldim}", levels, key="exp_bg_level", format_func=lambda v: f"{v:g}",
                                     help=tip("level"))
    return load_era5_field(ctx["model_cfg"], ss["selected_flt_time"], var, level)


def render(ctx):
    ss = st.session_state
    cfg, style = ctx["model_cfg"], ctx["style"]
    section("Channel explorer", "explorer_channel")
    if not ss.get("era5_ready", False):
        st.info("Choose a model and forecast time in the sidebar, then press **Load data**.")
        return
    if ctx["series"]:
        _render_series(ctx)
        return
    t, translator = ss["selected_flt_time"], ss["use_translator"]
    st.success(f"Loaded {cfg['label']} at {t:%Y-%m-%d %H:%M} UTC.")

    p_max = cfg["latent"]["processor_step_max"]
    channel, step = channel_controls(ctx["latent_dim"], p_max)
    with st.spinner("Loading latent data..."):
        latent_p = load_latent_step(cfg, t, step, translator, ctx["batch_num"])

    # --- clickable map (point, optional region) ---
    use_region = st.toggle("Use a region around the clicked point (for PCA and region statistics)",
                           key="exp_use_region")
    field = _background_field(ctx)
    lat0, lon0, radius, region = map_picker(ctx["mesh_lat"], ctx["mesh_lon"], key="exp_point",
                                            field=field, show_radius=use_region, default=(40.0, -100.0, 10.0),
                                            height=360)
    node = nearest_node(ctx["mesh_lat"], ctx["mesh_lon"], lat0, lon0)
    circle = geodesic_circle(lat0, lon0, radius) if use_region else None
    point = ([float(ctx["mesh_lat"][node])], [float(ctx["mesh_lon"][node])])

    # --- channel map + point inspection ---
    col_map, col_point = st.columns([3, 2])
    with col_map:
        sig = (cfg["key"], str(t), translator, channel, step, lat0, lon0, radius if use_region else None, style)
        show_figure("exp_channel_map", sig, lambda: plot_map(
            latent_p[:, channel], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
            title=f"Latent channel {channel}, processor step {step}, {t:%Y-%m-%d %H:%M} UTC",
            circle=circle, track=point, region_nodes=region if use_region else None,
            cbar_label="activation", figsize=ctx["figsize"], dpi=ctx["dpi"]))
        st.caption("★ marks the clicked point (nearest mesh node).")
    with col_point:
        st.markdown(f"**Clicked point:** {point[0][0]:.2f}°, {point[1][0]:.2f}° (node {node})")
        with st.spinner("Loading all processor steps..."):
            profile, steps = load_latents(cfg, t, nodes=[node], use_translator=translator,
                                          batch_num=ctx["batch_num"])
        show_figure("exp_point_profile", (cfg["key"], str(t), translator, node, channel, style), lambda: plot_lines(
            steps, {f"Channel {channel}": profile[:, 0, channel]}, style=style, colors=ctx["colors"],
            xlabel="Processor step", ylabel="Activation", title=f"Channel {channel} at the clicked point",
            figsize=(6, 3.2), dpi=ctx["dpi"]), export=False)
        idx, vals = node_top_channels(latent_p[node], N_POINT_CHANNELS)
        df = pd.DataFrame({"Channel": idx.astype(int), "Activation": np.round(vals, 3)})
        st.markdown(f"**Most active channels here** (step {step}) – click a row to show it:")
        _point_table(df, channel)

    col_hist, col_stats = st.columns([3, 2])
    with col_hist:
        show_figure("exp_channel_hist", (cfg["key"], str(t), translator, channel, step, style), lambda: plot_histograms(
            {f"Channel {channel}": latent_p[:, channel]}, style=style, colors=ctx["colors"],
            xlabel="Latent value", title=f"Channel {channel} over the globe (step {step})",
            figsize=(7, 3.2), dpi=ctx["dpi"]), export=False)
    with col_stats:
        values = latent_p[:, channel]
        stats = {"Global mean": values.mean(), "Global std": values.std(), "Global min": values.min(),
                 "Global max": values.max()}
        if use_region and len(region):
            stats.update({"Region mean": values[region].mean(), "Region max |value|": np.abs(values[region]).max()})
        st.dataframe(pd.DataFrame({"Statistic": list(stats), "Value": [f"{v:.3g}" for v in stats.values()]}),
                     hide_index=True)

    st.divider()
    _pca(ctx, latent_p, step, region if use_region else None, circle)
    st.divider()
    _embedding(ctx, latent_p[None], [t], step, region if use_region else None, circle,
               pca=ss["exp_pca_scores"][None] if ss.get("exp_pca_done") else None,
               pca_sig=("pca", ss.get("exp_pca_signature")), why="run PCA first")
    st.divider()
    paper_figure_section(ctx, _paper_sources(ctx, latent_p[None], channel, circle,
                                             ss["exp_pca_scores"][None] if ss.get("exp_pca_done") else None),
                         [t], single_label=f"{t:%Y-%m-%d %H:%M} UTC", key="exp_paperfig")


def _pca(ctx, latent_p, step, region, circle):
    ss = st.session_state
    cfg, style = ctx["model_cfg"], ctx["style"]
    section("PCA", "explorer_pca")
    c1, c2 = st.columns([1, 3])
    ss.setdefault("exp_n_pcs", 6)
    n_pcs = c1.number_input("Number of PCs (C)", 2, 64, step=1, key="exp_n_pcs", help=tip("n_pcs"))
    where = "the clicked region" if region is not None else "all mesh nodes"
    c2.markdown(f"PCA is fitted on **{where}** at processor step {step}.")
    if region is not None and len(region) == 0:
        st.warning("The region contains no mesh nodes – enlarge it or switch the region off.")
        return

    signature = (cfg["key"], str(ss["selected_flt_time"]), ss["use_translator"], step, int(n_pcs),
                 None if region is None else (ss["exp_point_lat"], ss["exp_point_lon"], ss["exp_point_radius"]))
    if st.button("Do PCA", key="exp_pca_button", type="primary"):
        try:
            X_fit = latent_p if region is None else latent_p[region]
            pca, scores, explained = fit_pca(X_fit, int(n_pcs), X_transform=latent_p)
        except ValueError as err:
            st.error(str(err))
            return
        ss.update(exp_pca=pca, exp_pca_scores=scores, exp_pca_explained=explained,
                  exp_pca_loadings=pca_loadings_table(pca), exp_pca_signature=signature, exp_pca_done=True)

    if not ss.get("exp_pca_done"):
        return
    if ss.get("exp_pca_signature") != signature:
        st.warning("Settings changed – press **Do PCA** again to update.")

    st.dataframe(ss["exp_pca_explained"], hide_index=True)
    scores = ss["exp_pca_scores"]
    cols = st.columns(3)
    for pc in range(scores.shape[1]):
        with cols[pc % 3]:
            show_figure(f"exp_pca_{pc}", (ss["exp_pca_signature"], style, pc), lambda pc=pc: plot_map(
                scores[:, pc], ctx["mesh_lat"], ctx["mesh_lon"], kind="pca", style=style, title=f"PC {pc}",
                circle=circle, cbar_label="PC score", figsize=ctx["figsize"], dpi=ctx["dpi"]))
    st.markdown("### Top contributing latent channels per principal component")
    st.dataframe(ss["exp_pca_loadings"], hide_index=True)


# =========================================================
# Time series
# =========================================================

def _render_series(ctx):
    ss = st.session_state
    cfg, style, series = ctx["model_cfg"], ctx["style"], ctx["series"]
    times, latents, step = series["times"], series["latents"], series["step"]
    st.success(f"Loaded {cfg['label']}: {len(times)} times from {times[0]:%Y-%m-%d %H} to "
               f"{times[-1]:%Y-%m-%d %H} UTC at processor step {step}.")

    channel, _ = channel_controls(ctx["latent_dim"], cfg["latent"]["processor_step_max"], fixed_step=step)
    use_region = st.toggle("Use a region around the clicked point (for PCA and region statistics)",
                           key="exp_use_region")
    field = _background_field(ctx)
    lat0, lon0, radius, region = map_picker(ctx["mesh_lat"], ctx["mesh_lon"], key="exp_point",
                                            field=field, show_radius=use_region, default=(40.0, -100.0, 10.0),
                                            height=360)
    node = nearest_node(ctx["mesh_lat"], ctx["mesh_lon"], lat0, lon0)
    circle = geodesic_circle(lat0, lon0, radius) if use_region else None
    point = ([float(ctx["mesh_lat"][node])], [float(ctx["mesh_lon"][node])])

    explain("series_viewer")
    fixed = ss.get("series_fixed_scale", True)
    vl = series_vlim(latents[:, :, channel], centred=True) if fixed else None
    col_map, col_point = st.columns([3, 2])
    with col_map:
        time_viewer("tv_exp_channel", times, lambda i: plot_map(
            latents[i, :, channel], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
            title=f"Latent channel {channel}, P={step}, {times[i]:%Y-%m-%d %H UTC}", circle=circle, track=point,
            vlim=vl, region_nodes=region if use_region else None, cbar_label="activation",
            figsize=ctx["figsize"], dpi=ctx["dpi"]),
            (series["id"], channel, style, fixed, lat0, lon0, radius if use_region else None))
        st.caption("★ marks the clicked point (nearest mesh node).")
    with col_point:
        st.markdown(f"**Clicked point:** {point[0][0]:.2f}°, {point[1][0]:.2f}° (node {node})")
        lines = {"clicked point": latents[:, node, channel]}
        if use_region and len(region):
            lines["region mean"] = latents[:, region, channel].mean(axis=1)
        show_figure("exp_series_point", (series["id"], channel, node, use_region, radius, style), lambda: plot_lines(
            times, lines, style=style, colors=ctx["colors"], x_is_time=True, xlabel="Forecast time (UTC)",
            ylabel="Activation", title=f"Channel {channel} over time", figsize=(6, 3.4), dpi=ctx["dpi"]),
            export=False)
        mean_abs = np.abs(latents[:, node, :]).mean(axis=0)
        idx = np.argsort(mean_abs)[::-1][:N_POINT_CHANNELS]
        df = pd.DataFrame({"Channel": idx.astype(int), "Mean |activation|": np.round(mean_abs[idx], 3)})
        st.markdown("**Most active channels here over the series** – click a row to show it:")
        _point_table(df, channel)

    st.divider()
    where = region if use_region and len(region) else np.array([node])
    correlation_section(ctx, [channel], region=where, circle=circle, key="exp_corr")
    st.divider()
    persistence_section(ctx, [channel], None, key="exp_pers")
    st.divider()
    section("PCA over time (EOF analysis)", "explorer_pca")
    ss["exp_pca_done"] = eof_section(ctx, fit_nodes=region if use_region and len(region) else None,
                                     circle=circle, region=region if use_region else None, key="exp_eof")
    st.divider()
    eof = ss.get("exp_eof")
    has_eof = bool(eof) and eof["signature"][0] == series["id"]
    _embedding(ctx, latents, times, step, region if use_region else None, circle,
               pca=eof["scores"] if has_eof else None, pca_sig=("eof", eof["signature"]) if has_eof else None,
               why="run PCA over time first")
    st.divider()
    paper_figure_section(ctx, _paper_sources(ctx, latents, channel, circle, eof["scores"] if has_eof else None),
                         times, key="exp_paperfig")


def _embedding(ctx, latents, times, step, region, circle, pca, pca_sig, why):
    ss = st.session_state
    n_top = int(ss.get("N_top", 9))
    first = latents[0] if region is None or not len(region) else latents[0][region]
    top = [int(c) for c in top_channels(first, n_top)]
    base = (ctx["model_cfg"]["key"], str(times[0]), len(times), step, ss.get("use_translator"),
            None if region is None else hash(np.asarray(region).tobytes()))
    sources = {
        "pca": {"data": pca, "label": f"PCA scores (C = {pca.shape[-1]})" if pca is not None else "PCA scores",
                "sig": pca_sig, "why": why},
        "top": {"data": latents[:, :, top], "label": f"Top {len(top)} channels" + (" in region" if region is not None else ""),
                "sig": ("top", base, tuple(top))},
        "all": {"data": latents, "label": f"All {latents.shape[-1]} channels", "sig": ("all", base)},
    }
    ss["exp_emb_done"] = embedding_section(ctx, sources, latents, region=region, circle=circle, times=times,
                                           key="exp_emb", title="Embedding & clusters")


def _paper_sources(ctx, latents, channel, circle, pca_scores):
    """Maps of the explorer available for the paper figure. latents/pca_scores: (times, nodes, ...)."""
    ss = st.session_state
    lat, lon = ctx["mesh_lat"], ctx["mesh_lon"]
    src = {f"Channel {channel}": {"title": f"Channel {channel}", "panel": lambda i: dict(
        values=latents[i, :, channel], lat=lat, lon=lon, kind="channel", circle=circle)}}
    if pca_scores is not None:
        for k in range(pca_scores.shape[-1]):
            src[f"PC{k}"] = {"title": pc_title(k), "panel": lambda i, k=k: dict(
                values=pca_scores[i, :, k], lat=lat, lon=lon, kind="pca", circle=circle)}
    state = ss.get("exp_emb_state")
    if ss.get("exp_emb_done") and state:
        labels_all = state["labels_all"]
        n = int(labels_all.max()) + 1
        src["Clusters"] = {"title": "Clusters", "panel": lambda i: dict(
            values=labels_all[i], lat=lat, lon=lon, kind="cluster", categories=n, circle=circle)}
    return src
