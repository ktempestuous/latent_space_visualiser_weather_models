# views/guided.py
#
# Guided region analysis (the paper's workflow), single forecast time:
#   Step 2 region -> Step 3 latents / top channels -> Step 4 cosine similarity -> Step 5 PCA

import time

import numpy as np
import pandas as pd
import streamlit as st

from analysis import (
    COSINE_REFERENCES,
    cosine_similarity_map,
    fit_pca,
    geodesic_circle,
    nearest_node,
    pca_loadings_table,
    reference_vector,
    top_channels,
)
from data_loading import load_era5_pair, load_latent_step, load_latents
from plotting import plot_histograms, plot_lines, plot_map
from ui_components import (
    build_pdf,
    clear_figures,
    explain,
    map_picker,
    section,
    series_vlim,
    show_figure,
    time_viewer,
    tip,
)
from views.embedding_view import embedding_section
from views.paper_figure import paper_figure_section, pc_title
from views.series_tools import correlation_section, eof_section, era5_series, persistence_section, tracking_section

DEFAULT_VARIABLE = ("geopot", 500.0)  # 500 hPa geopotential, as in the paper
EXPORT_ORDER = (
    ["fig_era", "fig_res", "fig_line", "fig_hist_top"]
    + [f"fig_latents_{i}" for i in range(18)]
    + ["fig_S_c_topN", "fig_S_c"]
)


def status():
    ss = st.session_state
    return [
        ("Data", ss.get("era5_ready", False)),
        ("Region", ss.get("location_ready", False)),
        ("Latents", ss.get("step3_done", False)),
        ("Similarity", ss.get("step4_done", False)),
        ("PCA", ss.get("step5_done", False)),
        ("Embedding & clusters", ss.get("emb_done", False)),
    ]


STEP_FIGURES = {3: ["fig_line", "fig_hist_top", "fig_latents_", "fig_series_"], 4: ["fig_S_c", "fig_track"],
                5: ["fig_pca_", "fig_eof"]}


def reset_after(step):
    """Reset results (and figures) of all steps after `step` (2 = region, 3 = latents, ...)."""
    ss = st.session_state
    if step < 2:
        ss["location_ready"] = False
    for s in range(max(step + 1, 3), 6):
        ss[f"step{s}_done"] = False
        ss[f"step{s}_signature"] = None
        clear_figures(STEP_FIGURES[s])
        ss.pop(f"pdf_step{s}", None)
    ss.pop("emb_state", None)
    ss["emb_done"] = False
    clear_figures(["fig_emb_"])


def render(ctx):
    ss = st.session_state
    section("Step 1: Select initial parameters", "step1")
    if not ss.get("era5_ready", False):
        st.info("Choose a model and forecast time in the sidebar, then press **Load data**.")
        return
    series = ctx["series"]
    if series:
        times = series["times"]
        st.success(f"Loaded {ctx['model_cfg']['label']}: {len(times)} times from {times[0]:%Y-%m-%d %H} to "
                   f"{times[-1]:%Y-%m-%d %H} UTC at processor step {series['step']}.")
    else:
        st.success(f"Loaded {ctx['model_cfg']['label']} at {ss['selected_flt_time']:%Y-%m-%d %H:%M} UTC.")
    st.divider()

    region = _step2_series(ctx) if series else _step2(ctx)
    st.divider()
    if ss.get("location_ready", False):
        if series:
            _step3_series(ctx, region)
        else:
            _step3(ctx, region)
        st.divider()
    if ss.get("step3_done", False):
        if series:
            _step4_series(ctx)
            st.divider()
            _step5_series(ctx)
        else:
            _step4(ctx)
            st.divider()
            _step5(ctx)
        st.divider()
        _step6(ctx)
    st.divider()
    times = series["times"] if series else [ss["selected_flt_time"]]
    paper_figure_section(ctx, _paper_sources(ctx), times, single_label=f"{times[0]:%Y-%m-%d %H:%M} UTC",
                         key="paperfig")


# ---------------------------------------------------------
# Step 2: region
# ---------------------------------------------------------

def _variable_and_level(era5_vars):
    ss = st.session_state
    st.sidebar.markdown("## Step 2 Settings")
    if ss.get("selected_var") not in era5_vars:
        ss["selected_var"] = DEFAULT_VARIABLE[0] if DEFAULT_VARIABLE[0] in era5_vars else next(iter(era5_vars))
    var = st.sidebar.selectbox("Select variable", list(era5_vars), key="selected_var", help=tip("variable"))
    ldim, levels = era5_vars[var]
    if ldim is None:
        return var, None, None
    levels = [float(v) for v in levels]
    if ss.get("selected_level_value") not in levels:
        ss["selected_level_value"] = DEFAULT_VARIABLE[1] if DEFAULT_VARIABLE[1] in levels else levels[0]
    level = st.sidebar.selectbox(f"Select {ldim}", levels, key="selected_level_value", help=tip("level"),
                                 format_func=lambda v: f"{v:g}")
    return var, level, ldim


def _step2(ctx):
    ss = st.session_state
    cfg, style, t = ctx["model_cfg"], ctx["style"], ss["selected_flt_time"]
    section("Step 2: Select location", "step2")

    var, level, ldim = _variable_and_level(ss["era5_vars"])
    pair = load_era5_pair(cfg, t, var, level)

    lat0, lon0, radius, region = map_picker(
        ctx["mesh_lat"], ctx["mesh_lon"], key="overlay",
        field={"data": pair["fit"], "lat": pair["lat"], "lon": pair["lon"]},
    )
    circle = geodesic_circle(lat0, lon0, radius)
    ss["circle"] = circle

    fit_time = t - pd.Timedelta(hours=6)
    level_txt = f", for {ldim}={level:g}" if level is not None else ""
    units = f" [{pair['units']}]" if pair["units"] else ""
    sig = (cfg["key"], str(t), var, level, lat0, lon0, radius, style)

    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_era", sig, lambda: plot_map(
            pair["fit"], pair["lat"], pair["lon"], kind="field", style=style, circle=circle,
            title=f"f(t_init) | ERA5 ({var}) @ forecast initialisation ({fit_time:%Y-%m-%d %H:%M UTC}){level_txt}",
            cbar_label=f"{var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]))
    with col2:
        show_figure("fig_res", sig, lambda: plot_map(
            pair["residual"], pair["lat"], pair["lon"], kind="residual", style=style, circle=circle,
            title=f"f(t) - f(t_init) | Residual of {var}{level_txt}",
            cbar_label=f"Δ {var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]))
    st.caption("The circle shows the region whose mesh nodes are used in the next steps.")

    ss["export_meta_region"] = {"selected_var": var, "selected_level_value": level}
    if len(region) == 0:
        st.warning("No mesh nodes inside the circle – enlarge the radius.")
    if st.button("Use selected area", key="confirm_area_button", type="primary", disabled=len(region) == 0):
        ss["location_ready"] = True
        reset_after(2)
    if ss.get("location_ready", False):
        st.info("Area selected. Ready to extract latent data.")
    return region


# ---------------------------------------------------------
# Step 3: latents and top channels
# ---------------------------------------------------------

def _step3_signature():
    ss = st.session_state
    return (
        str(ss.get("selected_flt_time")), ss.get("use_translator"),
        float(ss["overlay_lat"]), float(ss["overlay_lon"]), float(ss["overlay_radius"]),
        int(ss["N_top"]),
    )


def _compute_step3(ctx, region):
    ss = st.session_state
    start = time.time()
    with st.spinner("Processing latent data..."):
        latent_region, steps = load_latents(
            ctx["model_cfg"], ss["selected_flt_time"], nodes=region,
            use_translator=ss["use_translator"], batch_num=ctx["batch_num"],
        )
    ss["selected_nodes"] = region
    ss["selected_coords_df"] = pd.DataFrame({"Latitude": ctx["mesh_lat"][region], "Longitude": ctx["mesh_lon"][region]})
    ss["latent_region"] = latent_region  # (steps, region nodes, latent_dim)
    ss["steps"] = steps
    ss["top_channels_idx"] = top_channels(latent_region[-1], int(ss["N_top"]))
    ss["step3_load_seconds"] = time.time() - start
    ss["step3_done"] = True


def full_latent_at_step(ctx, step):
    """All mesh nodes at one processor step (cached loader)."""
    ss = st.session_state
    return load_latent_step(ctx["model_cfg"], ss["selected_flt_time"], int(step),
                            ss["use_translator"], ctx["batch_num"])


def _step3(ctx, region):
    ss = st.session_state
    section("Step 3: Extract latent data and first analysis", "step3")

    signature = _step3_signature()
    if st.button("Extract latent data", key="step3_button", type="primary"):
        if ss.get("step3_signature") != signature or not ss.get("step3_done"):
            reset_after(3)
            ss["step3_signature"] = signature
            _compute_step3(ctx, region)
        ss["step3_done"] = True

    if not ss.get("step3_done", False):
        return
    if ss.get("step3_signature") != signature:
        st.warning("The region, time or settings changed since the latents were extracted – press **Extract latent data** again.")

    st.success(f"Latent loaded in {ss.get('step3_load_seconds', 0):.3f} seconds")
    _render_step3(ctx)
    st.info("Ready to analyse latent space. Go ahead with either steps 4 or 5.")


def _render_step3(ctx):
    ss = st.session_state
    style, colors = ctx["style"], ctx["colors"]
    indices = ss["selected_nodes"]
    latent_region = ss["latent_region"]
    top_idx = ss["top_channels_idx"]
    n_top = len(top_idx)
    circle = ss["circle"]

    with st.expander(f"Coordinates of the {len(indices)} selected mesh nodes"):
        st.dataframe(ss["selected_coords_df"])

    st.sidebar.markdown("## Step 3 Settings")
    p_max = ctx["model_cfg"]["latent"]["processor_step_max"]
    ss.setdefault("selected_proc_step", 10)
    proc_step = st.sidebar.slider("Processor step", 0, p_max, key="selected_proc_step", help=tip("proc_step"))
    st.caption(f"Found {len(indices)} mesh nodes. Use the sidebar to select the processor step for the histogram and maps below.")

    latent_p = full_latent_at_step(ctx, proc_step)
    base_sig = (ss["step3_signature"], style)

    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_line", base_sig, lambda: plot_lines(
            ss["steps"], {f"Channel {ch}": np.abs(latent_region[:, :, ch]).max(axis=1) for ch in top_idx},
            style=style, colors=colors, xlabel="Processor Step", ylabel="Max Latent Activation (selected nodes)",
            title=f"Max value of top {n_top} latent channels across processor steps in selected region",
            figsize=ctx["figsize_hist"], dpi=ctx["dpi"]))
    with col2:
        show_figure("fig_hist_top", base_sig + (proc_step,), lambda: plot_histograms(
            {f"Channel {ch}": latent_p[:, ch] for ch in top_idx},
            style=style, colors=colors, xlabel="Latent value",
            title=f"Histogram of top {n_top} latent channels at processor step {proc_step} over globe",
            figsize=ctx["figsize_hist"], dpi=ctx["dpi"]))
    st.caption(f"Line plot: maximum of each of the top {n_top} channels inside the region; "
               "the channels were selected at the final processor step.")

    st.markdown(f"### Global activations of top {n_top} latent channels")
    cols = st.columns(3)
    for i, ch in enumerate(top_idx):
        with cols[i % 3]:
            show_figure(f"fig_latents_{i}", base_sig + (proc_step, int(ch)), lambda ch=ch: plot_map(
                latent_p[:, ch], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
                title=f"Latent Channel {ch} Activations", circle=circle, region_nodes=indices,
                cbar_label="activation", figsize=ctx["figsize"], dpi=ctx["dpi"]))


# ---------------------------------------------------------
# Step 4: cosine similarity
# ---------------------------------------------------------

def _step4(ctx):
    ss = st.session_state
    section("Step 4: Cosine Similarity Analysis", "step4")
    n_top = len(ss["top_channels_idx"])

    ss.setdefault("cosine_reference", "first")
    ref_mode = st.radio("Reference vector", list(COSINE_REFERENCES), format_func=COSINE_REFERENCES.get,
                        key="cosine_reference", horizontal=True, help=tip("cosine_ref"))
    signature = (ss.get("step3_signature"), int(ss.get("selected_proc_step", 10)), ref_mode)

    if st.button("Do cosine similarity analysis", key="step4_button", type="primary"):
        if ss.get("step4_signature") != signature or not ss.get("step4_done"):
            ss["step4_signature"] = signature
            latent_p = full_latent_at_step(ctx, ss["selected_proc_step"])
            region = ss["selected_nodes"]
            center = nearest_node(ctx["mesh_lat"], ctx["mesh_lon"], ss["overlay_lat"], ss["overlay_lon"])
            ref = reference_vector(latent_p, region, ref_mode, center)
            top = ss["top_channels_idx"]
            ss["cosine_sims_all"] = cosine_similarity_map(latent_p, ref)
            ss["cosine_sims_topN"] = cosine_similarity_map(latent_p[:, top], ref[top])
        ss["step4_done"] = True

    if not ss.get("step4_done", False):
        return
    if ss.get("step4_signature") != signature:
        st.warning("Settings changed – press **Do cosine similarity analysis** again to update.")

    style, sig = ctx["style"], (ss["step4_signature"], ctx["style"])
    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_S_c_topN", sig, lambda: plot_map(
            ss["cosine_sims_topN"], ctx["mesh_lat"], ctx["mesh_lon"], kind="cosine", style=style,
            title=f"Cosine Similarity of top {n_top} channels", circle=ss["circle"], vlim=1.0,
            region_nodes=ss["selected_nodes"], cbar_label="cosine similarity",
            figsize=ctx["figsize"], dpi=ctx["dpi"]))
    with col2:
        show_figure("fig_S_c", sig, lambda: plot_map(
            ss["cosine_sims_all"], ctx["mesh_lat"], ctx["mesh_lon"], kind="cosine", style=style,
            title="Cosine Similarity of all channels", circle=ss["circle"], vlim=1.0,
            region_nodes=ss["selected_nodes"], cbar_label="cosine similarity",
            figsize=ctx["figsize"], dpi=ctx["dpi"]))

    _download_report(ctx, include_pca=False, key="step4")


# ---------------------------------------------------------
# Step 5: PCA
# ---------------------------------------------------------

def _step5(ctx):
    ss = st.session_state
    section("Step 5: Principal Component Analysis", "step5")

    st.sidebar.markdown("## Step 5 Settings")
    ss.setdefault("n_pcs", 8)
    n_pcs = st.sidebar.number_input("Number of PCs (PCA)", min_value=2, max_value=64, step=1, key="n_pcs",
                                    help=tip("n_pcs"))
    signature = (ss.get("step3_signature"), int(ss.get("selected_proc_step", 10)), int(n_pcs))

    if st.button("Do PCA", key="step5_button", type="primary"):
        if ss.get("step5_signature") != signature or not ss.get("step5_done"):
            ss["step5_signature"] = signature
            ss["step5_done"] = False
            latent_p = full_latent_at_step(ctx, ss["selected_proc_step"])
            try:
                pca, scores, explained = fit_pca(latent_p[ss["selected_nodes"]], int(n_pcs), X_transform=latent_p)
            except ValueError as err:
                st.error(str(err))
                return
            ss["pca_model"] = pca
            ss["X_pca_all"] = scores
            ss["df_explained_variance"] = explained
            ss["df_pca_loadings"] = pca_loadings_table(pca)
        ss["step5_done"] = True

    if not ss.get("step5_done", False) or "X_pca_all" not in ss:
        return
    if ss.get("step5_signature") != signature:
        st.warning("Settings changed – press **Do PCA** again to update.")

    st.markdown("### Explained variance ratio for each principal component")
    st.dataframe(ss["df_explained_variance"], width="stretch")

    style, sig = ctx["style"], (ss["step5_signature"], ctx["style"])
    scores = ss["X_pca_all"]
    st.markdown("### Global activations of principal components")
    cols = st.columns(3)
    for pc in range(scores.shape[1]):
        with cols[pc % 3]:
            show_figure(f"fig_pca_{pc}", sig + (pc,), lambda pc=pc: plot_map(
                scores[:, pc], ctx["mesh_lat"], ctx["mesh_lon"], kind="pca", style=style,
                title=f"PC {pc}", circle=ss["circle"], region_nodes=ss["selected_nodes"],
                cbar_label="PC score", figsize=ctx["figsize"], dpi=ctx["dpi"]))

    st.markdown("### Top contributing latent channels per principal component")
    st.caption("Value in parenthesis is value of principle axis in feature space")
    st.dataframe(ss["df_pca_loadings"], width="stretch")

    _download_report(ctx, include_pca=True, key="step5")


# ---------------------------------------------------------
# PDF report
# ---------------------------------------------------------

def _metadata_lines(ctx):
    ss = st.session_state
    region = ss.get("export_meta_region", {})
    return [
        f"Selected model: {ctx['model_cfg']['key']}",
        f"Model label: {ctx['model_cfg']['label']}",
        "",
        f"Selected flt time: {ss.get('selected_flt_time')}",
        f"Use translator: {ss.get('use_translator')}",
        f"Selected variable: {region.get('selected_var')}",
        f"Selected level: {region.get('selected_level_value')}",
        f"Overlay lat/lon: {ss.get('overlay_lat')}, {ss.get('overlay_lon')}",
        f"Overlay radius (deg): {ss.get('overlay_radius')}",
        f"N_top: {ss.get('N_top')}",
        f"Selected processor step: {ss.get('selected_proc_step')}",
        f"Selected mesh nodes: {len(ss.get('selected_nodes', []))}",
        f"Cosine reference: {COSINE_REFERENCES.get(ss.get('cosine_reference'))}",
        f"Number of PCs: {ss.get('n_pcs')}",
        f"Plot style: {ctx['style']}",
    ]


def _download_report(ctx, include_pca, key):
    ss = st.session_state
    keys = list(EXPORT_ORDER)
    tables = []
    if include_pca:
        keys += [f"fig_pca_{i}" for i in range(64)]
        tables = [
            ("Explained Variance Ratio for Each Principal Component", ss.get("df_explained_variance")),
            ("Top Contributing Latent Channels per Principal Component", ss.get("df_pca_loadings")),
        ]
    if st.button("Create PDF report", key=f"make_pdf_{key}"):
        ss[f"pdf_{key}"] = build_pdf(_metadata_lines(ctx), tables, keys)
    if ss.get(f"pdf_{key}"):
        st.download_button("Download PDF report", ss[f"pdf_{key}"], file_name="latent_space_report.pdf",
                           mime="application/pdf", key=f"download_{key}_pdf")


# =========================================================
# Time series versions of the steps
# =========================================================

def _step2_series(ctx):
    ss = st.session_state
    cfg, style, series = ctx["model_cfg"], ctx["style"], ctx["series"]
    times = series["times"]
    section("Step 2: Select location", "step2")

    var, level, ldim = _variable_and_level(ss["era5_vars"])
    era = era5_series(ctx, var, level)
    lat0, lon0, radius, region = map_picker(
        ctx["mesh_lat"], ctx["mesh_lon"], key="overlay",
        field={"data": era["fit"][0], "lat": era["lat"], "lon": era["lon"]},
    )
    circle = geodesic_circle(lat0, lon0, radius)
    ss["circle"] = circle

    explain("series_viewer")
    fixed = ss.get("series_fixed_scale", True)
    level_txt = f", {ldim}={level:g}" if level is not None else ""
    units = f" [{era['units']}]" if era["units"] else ""
    vl_fit = series_vlim(era["fit"], centred=False) if fixed else None
    vl_res = series_vlim(era["residual"], centred=True) if fixed else None
    sig = (series["id"], var, level, lat0, lon0, radius, style, fixed)
    col1, col2 = st.columns(2)
    with col1:
        time_viewer("tv_era", times, lambda i: plot_map(
            era["fit"][i], era["lat"], era["lon"], kind="field", style=style, circle=circle, vlim=vl_fit,
            title=f"ERA5 {var}{level_txt} at initialisation ({times[i] - pd.Timedelta(hours=6):%Y-%m-%d %H UTC})",
            cbar_label=f"{var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]), sig)
    with col2:
        time_viewer("tv_res", times, lambda i: plot_map(
            era["residual"][i], era["lat"], era["lon"], kind="residual", style=style, circle=circle, vlim=vl_res,
            title=f"6 h change of {var}{level_txt} (forecast time {times[i]:%Y-%m-%d %H UTC})",
            cbar_label=f"Δ {var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]), sig)

    ss["export_meta_region"] = {"selected_var": var, "selected_level_value": level}
    if len(region) == 0:
        st.warning("No mesh nodes inside the circle – enlarge the radius.")
    if st.button("Use selected area", key="confirm_area_button", type="primary", disabled=len(region) == 0):
        ss["location_ready"] = True
        reset_after(2)
    if ss.get("location_ready", False):
        st.info("Area selected. Ready to extract latent data.")
    return region


SERIES_RANKING = {"first": "at the first time", "all": "over the whole series"}
REGION_STATS = {"max": "maximum |value| in region", "mean": "mean over region"}


def region_series(latent_region, channel, stat):
    """Region statistic of one channel over time: latent_region (times, region nodes, D) -> (times,)."""
    values = latent_region[:, :, channel]
    return np.abs(values).max(axis=1) if stat == "max" else values.mean(axis=1)


def _step3_series(ctx, region):
    ss = st.session_state
    style, series = ctx["style"], ctx["series"]
    times, latents = series["times"], series["latents"]
    section("Step 3: Extract latent data and first analysis", "step3")

    ss.setdefault("series_rank", "first")
    rank = st.radio("Choose the top channels", list(SERIES_RANKING), format_func=SERIES_RANKING.get,
                    key="series_rank", horizontal=True,
                    help="Rank channels by their activation in the region at the first time, or over all times.")
    signature = (series["id"], float(ss["overlay_lat"]), float(ss["overlay_lon"]), float(ss["overlay_radius"]),
                 int(ss["N_top"]), rank)
    if st.button("Extract latent data", key="step3_button", type="primary"):
        if ss.get("step3_signature") != signature or not ss.get("step3_done"):
            reset_after(3)
            latent_region = latents[:, region, :]  # (times, region nodes, D)
            ranked = latent_region[0] if rank == "first" else latent_region.reshape(-1, latent_region.shape[-1])
            ss.update(selected_nodes=region, latent_region_series=latent_region,
                      top_channels_idx=top_channels(ranked, int(ss["N_top"])), step3_signature=signature)
        ss["step3_done"] = True

    if not ss.get("step3_done", False):
        return
    if ss.get("step3_signature") != signature:
        st.warning("The region or settings changed – press **Extract latent data** again.")

    top = [int(c) for c in ss["top_channels_idx"]]
    latent_region = ss["latent_region_series"]
    st.caption(f"{len(ss['selected_nodes'])} mesh nodes in the region · processor step {series['step']} · "
               f"top channels: {', '.join(map(str, top))}")

    explain("series_region")
    ss.setdefault("series_region_stat", "max")
    stat = st.radio("Region statistic", list(REGION_STATS), format_func=REGION_STATS.get,
                    key="series_region_stat", horizontal=True)
    show_figure("fig_series_lines", (ss["step3_signature"], stat, style), lambda: plot_lines(
        times, {f"Channel {ch}": region_series(latent_region, ch, stat) for ch in top},
        style=style, colors=ctx["colors"], x_is_time=True, xlabel="Forecast time (UTC)",
        ylabel=f"Activation ({REGION_STATS[stat]})",
        title=f"Top {len(top)} channels in the region over time (processor step {series['step']})",
        figsize=(11, 4.5), dpi=ctx["dpi"]))

    st.markdown("### Channel maps over time")
    if ss.get("series_map_channel") not in top:
        ss["series_map_channel"] = top[0]
    ch = st.selectbox("Channel shown on the map", top, key="series_map_channel")
    fixed = ss.get("series_fixed_scale", True)
    vl = series_vlim(latents[:, :, ch], centred=True) if fixed else None
    time_viewer("tv_channel", times, lambda i: plot_map(
        latents[i, :, ch], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
        title=f"Latent channel {ch} at {times[i]:%Y-%m-%d %H UTC}", circle=ss["circle"], vlim=vl,
        region_nodes=ss["selected_nodes"], cbar_label="activation", figsize=ctx["figsize"], dpi=ctx["dpi"]),
        (ss["step3_signature"], ch, style, fixed))

    st.divider()
    persistence_section(ctx, top, latent_region, key="pers")
    st.divider()
    region_meta = ss.get("export_meta_region", {})
    default_var = (region_meta.get("selected_var", "geopot"), region_meta.get("selected_level_value"))
    correlation_section(ctx, top, region=ss["selected_nodes"], circle=ss["circle"], key="corr",
                        default_var=default_var)


def _step4_series(ctx):
    ss = st.session_state
    section("Step 4: Cosine similarity over time – feature tracking", "step4")
    ss["step4_done"] = tracking_section(ctx, ss["selected_nodes"], float(ss["overlay_lat"]),
                                        float(ss["overlay_lon"]), ss["circle"], key="track")


def _step5_series(ctx):
    ss = st.session_state
    section("Step 5: PCA over time (EOF analysis)", "step5")
    ss["step5_done"] = eof_section(ctx, fit_nodes=ss["selected_nodes"], circle=ss["circle"],
                                   region=ss["selected_nodes"], key="eof")


# ---------------------------------------------------------
# Step 6: embedding & clusters (single time and time series)
# ---------------------------------------------------------

def _step6(ctx):
    ss = st.session_state
    top = [int(c) for c in ss["top_channels_idx"]]
    series = ctx["series"]
    if series:
        latents, times, step = series["latents"], series["times"], series["step"]
        eof = ss.get("eof")
        pca = eof["scores"] if eof and eof["signature"][0] == series["id"] else None
        pca_sig = None if pca is None else ("eof", eof["signature"])
        why = "run Step 5 (PCA over time) first"
    else:
        step = int(ss.get("selected_proc_step", 10))
        latents = full_latent_at_step(ctx, step)[None]
        times = [ss["selected_flt_time"]]
        pca = ss["X_pca_all"][None] if ss.get("step5_done") and "X_pca_all" in ss else None
        pca_sig = ("pca", ss.get("step5_signature"))
        why = "run Step 5 (PCA) first"
    base = (ss.get("step3_signature"), step)
    sources = {
        "pca": {"data": pca, "label": f"PCA scores (C = {pca.shape[-1]})" if pca is not None else "PCA scores",
                "sig": pca_sig, "why": why},
        "top": {"data": latents[:, :, top], "label": f"Top {len(top)} channels", "sig": ("top", base)},
        "all": {"data": latents, "label": f"All {latents.shape[-1]} channels", "sig": ("all", base)},
    }
    ss["emb_done"] = embedding_section(ctx, sources, latents, region=ss["selected_nodes"], circle=ss["circle"],
                                       times=times, key="emb")


# ---------------------------------------------------------
# Maps available for the paper figure
# ---------------------------------------------------------

def _paper_sources(ctx):
    ss = st.session_state
    cfg, series = ctx["model_cfg"], ctx["series"]
    lat, lon = ctx["mesh_lat"], ctx["mesh_lon"]
    circle = ss.get("circle")
    src = {}

    meta = ss.get("export_meta_region", {})
    var, level = meta.get("selected_var"), meta.get("selected_level_value")
    if var:
        lvl = f"{level:g}hPa " if level is not None else ""
        if series:
            era = era5_series(ctx, var, level)
            fit = lambda i: era["fit"][i]  # noqa: E731
            res = lambda i: era["residual"][i]  # noqa: E731
            glat, glon = era["lat"], era["lon"]
        else:
            pair = load_era5_pair(cfg, ss["selected_flt_time"], var, level)
            fit = lambda i: pair["fit"]  # noqa: E731
            res = lambda i: pair["residual"]  # noqa: E731
            glat, glon = pair["lat"], pair["lon"]
        src[f"ERA5 {lvl}{var}"] = {"title": f"{lvl}{var}", "panel": lambda i: dict(
            values=fit(i), lat=glat, lon=glon, kind="field", circle=circle)}
        src[f"ERA5 {lvl}{var} residual"] = {"title": f"{lvl}{var} residual", "panel": lambda i: dict(
            values=res(i), lat=glat, lon=glon, kind="residual", circle=circle)}

    if ss.get("step3_done"):
        latents = series["latents"] if series else full_latent_at_step(ctx, ss.get("selected_proc_step", 10))[None]
        for ch in [int(c) for c in ss["top_channels_idx"]]:
            src[f"Channel {ch}"] = {"title": f"Channel {ch}", "panel": lambda i, ch=ch: dict(
                values=latents[i if series else 0, :, ch], lat=lat, lon=lon, kind="channel", circle=circle)}

    if ss.get("step4_done"):
        if series and ss.get("track"):
            tr = ss["track"]
            t_lat, t_lon = lat[tr["nodes"]], lon[tr["nodes"]]
            src["Feature tracking"] = {"title": "Cosine similarity", "panel": lambda i: dict(
                values=tr["maps"][i], lat=lat, lon=lon, kind="cosine", vlim=1.0, circle=circle,
                track=(t_lat[: i + 1], t_lon[: i + 1]))}
        elif not series and "cosine_sims_all" in ss:
            for name, k in (("all channels", "cosine_sims_all"), ("top channels", "cosine_sims_topN")):
                src[f"Cosine similarity ({name})"] = {"title": "Cosine similarity", "panel": lambda i, k=k: dict(
                    values=ss[k], lat=lat, lon=lon, kind="cosine", vlim=1.0, circle=circle)}

    if ss.get("step5_done"):
        scores = ss["eof"]["scores"] if series and ss.get("eof") else (None if series else ss.get("X_pca_all"))
        if scores is not None:
            for k in range(scores.shape[-1]):
                src[f"PC{k}"] = {"title": pc_title(k), "panel": lambda i, k=k: dict(
                    values=scores[i, :, k] if series else scores[:, k], lat=lat, lon=lon, kind="pca", circle=circle)}

    state = ss.get("emb_state")
    if ss.get("emb_done") and state:
        labels_all = state["labels_all"]
        n = int(labels_all.max()) + 1
        src["Clusters"] = {"title": "Clusters", "panel": lambda i: dict(
            values=labels_all[i if series else 0], lat=lat, lon=lon, kind="cluster", categories=n, circle=circle)}
    return src
