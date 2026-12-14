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
    pc_summary,
    pca_loadings_table,
    reference_vector,
    top_channels,
)
from data_loading import load_era5_pair, load_latent_step, load_latents
from explanations import LOADINGS_CAPTION
from plotting import plot_histograms, plot_lines, plot_map
from time_player import time_viewer
from ui_components import (
    clear_figures,
    explain,
    init_time,
    loaded_banner,
    map_picker,
    region_meta,
    section,
    series_vlim,
    show_figure,
    tip,
    viewer_hint,
)
from views.embedding_view import embedding_section
from views.paper_figure import paper_figure_section, pc_title
from views.series_tools import correlation_section, eof_section, era5_series, tracking_section

DEFAULT_VARIABLE = ("geopot", 500.0)  # 500 hPa geopotential, as in the paper
FIELD_WHEN = {"init": "Initialisation (model input)", "forecast": "Forecast time (model target)"}
FIELD_WHEN_SHORT = {"init": "initialisation", "forecast": "forecast time"}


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
    loaded_banner(ctx)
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


def _map_settings():
    """Sidebar (Step 2): which time the left meteorological map shows, and the region circle on the maps."""
    ss = st.session_state
    ss.setdefault("guided_field_when", "init")
    when = st.sidebar.radio("Left map shows the field at", list(FIELD_WHEN), format_func=FIELD_WHEN.get,
                            key="guided_field_when", help=tip("field_time_guided"))
    ss.setdefault("guided_circle", True)
    st.sidebar.toggle("Region circle on latent and analysis maps", key="guided_circle", help=tip("show_circle"))
    return when


def _analysis_circle():
    """Region circle for latent and analysis maps (None when switched off in the sidebar)."""
    ss = st.session_state
    return ss.get("circle") if ss.get("guided_circle", True) else None


def _field_panel(ctx, circle):
    """
    The left meteorological map of Step 2 over time (at initialisation or forecast time, as chosen in the
    sidebar) as a date-viewer panel ((draw, shared signature), title). The frames are shared, so the
    viewers of the channel maps and of the PCA show the same maps without drawing them again.
    """
    ss = st.session_state
    series, style = ctx["series"], ctx["style"]
    times = series["times"]
    meta = ss["export_meta_region"]
    var, level, when = meta["selected_var"], meta["selected_level_value"], meta["field_when"]
    era = era5_series(ctx, var, level)
    data = era["fit"] if when == "init" else era["flt"]
    fixed = ss.get("series_fixed_scale", True)
    vl = series_vlim(data, centred=False) if fixed else None
    lvl = f" {level:g} hPa" if level is not None else ""
    units = f" [{era['units']}]" if era["units"] else ""

    def draw(i):
        shown = init_time(times[i]) if when == "init" else times[i]
        return plot_map(data[i], era["lat"], era["lon"], kind="field", style=style, circle=circle, vlim=vl,
                        title=f"ERA5 {var}{lvl} at {FIELD_WHEN_SHORT[when]} ({shown:%Y-%m-%d %H} UTC)",
                        cbar_label=f"{var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"])

    region = None if circle is None else (float(ss["overlay_lat"]), float(ss["overlay_lon"]), float(ss["overlay_radius"]))
    shared = ("guided_field", series["id"], var, level, when, style, fixed, region)
    title = f"ERA5 {var}{lvl} at {FIELD_WHEN_SHORT[when]}" + (" (6 h before the forecast time)" if when == "init" else "")
    return (draw, shared), title


def _step2(ctx):
    ss = st.session_state
    cfg, style, t = ctx["model_cfg"], ctx["style"], ss["selected_flt_time"]
    section("Step 2: Select location", "step2")

    var, level, ldim = _variable_and_level(ss["era5_vars"])
    when = _map_settings()
    pair = load_era5_pair(cfg, t, var, level)

    fit_time = init_time(t)
    level_txt = f", for {ldim}={level:g}" if level is not None else ""
    lvl = f" {level:g} hPa" if level is not None else ""
    left = pair["fit"] if when == "init" else pair["flt"]
    left_time = fit_time if when == "init" else t
    left_txt = FIELD_WHEN_SHORT[when]
    lat0, lon0, radius, region = map_picker(
        ctx["mesh_lat"], ctx["mesh_lon"], key="overlay",
        field={"data": left, "lat": pair["lat"], "lon": pair["lon"]},
        field_label=f"ERA5 {var}{lvl} at {left_txt} ({left_time:%Y-%m-%d %H} UTC)",
    )
    circle = geodesic_circle(lat0, lon0, radius)
    ss["circle"] = circle

    units = f" [{pair['units']}]" if pair["units"] else ""
    sig = (cfg["key"], str(t), var, level, lat0, lon0, radius, style)
    meta = {"Meteorological variable": f"ERA5 {var}{lvl}", **region_meta(lat0, lon0, radius, len(region))}

    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_era", sig + (when,), lambda: plot_map(
            left, pair["lat"], pair["lon"], kind="field", style=style, circle=circle,
            title=(f"{'f(t_init)' if when == 'init' else 'f(t)'} | ERA5 ({var}) at {left_txt} "
                   f"({left_time:%Y-%m-%d %H:%M UTC}){level_txt}"),
            cbar_label=f"{var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]),
            title=f"ERA5 {var}{lvl} at {left_txt}", meta={**meta, "Shown": f"{left_txt}, {left_time:%Y-%m-%d %H:%M} UTC"})
        st.caption(f"ERA5 {var}{lvl} at the **{left_txt}**, {left_time:%Y-%m-%d %H:%M} UTC"
                   + (" (6 h before the forecast time)." if when == "init" else "."))
    with col2:
        show_figure("fig_res", sig, lambda: plot_map(
            pair["residual"], pair["lat"], pair["lon"], kind="residual", style=style, circle=circle,
            title=f"f(t) - f(t_init) | 6-hour change of {var}{level_txt} ({fit_time:%H} → {t:%H} UTC)",
            cbar_label=f"Δ {var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]),
            title=f"ERA5 {var}{lvl}: 6-hour change (residual)",
            meta={**meta, "Shown": f"forecast time minus initialisation ({fit_time:%Y-%m-%d %H} → {t:%H} UTC)"})
        st.caption(f"Its **6-hour change** from the initialisation to the forecast time "
                   f"({fit_time:%H} → {t:%H} UTC): red = increase, blue = decrease.")
    st.caption("The circle shows the region whose mesh nodes are used in the next steps.")

    ss["export_meta_region"] = {"selected_var": var, "selected_level_value": level, "field_when": when}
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
    st.info("Latent data ready. Continue with Step 4 (cosine similarity) and/or Step 5 (PCA); "
            "Step 6 (embedding & clusters) can use the PCA result of Step 5.")


def _render_step3(ctx):
    ss = st.session_state
    style, colors = ctx["style"], ctx["colors"]
    indices = ss["selected_nodes"]
    latent_region = ss["latent_region"]
    top_idx = ss["top_channels_idx"]
    n_top = len(top_idx)
    circle = _analysis_circle()

    with st.expander(f"Coordinates of the {len(indices)} selected mesh nodes"):
        st.dataframe(ss["selected_coords_df"])

    st.sidebar.markdown("## Step 3 Settings")
    p_max = ctx["model_cfg"]["latent"]["processor_step_max"]
    ss.setdefault("selected_proc_step", 10)
    proc_step = st.sidebar.slider("Processor step", 0, p_max, key="selected_proc_step", help=tip("proc_step"))
    st.caption(f"Found {len(indices)} mesh nodes. Use the sidebar to select the processor step for the histogram and maps below.")

    latent_p = full_latent_at_step(ctx, proc_step)
    base_sig = (ss["step3_signature"], style, circle is not None)
    meta = {**_region_meta(), "Top channels (T)": n_top}

    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_line", base_sig, lambda: plot_lines(
            ss["steps"], {f"Channel {ch}": np.abs(latent_region[:, :, ch]).max(axis=1) for ch in top_idx},
            style=style, colors=colors, xlabel="Processor Step", ylabel="Max Latent Activation (selected nodes)",
            title=f"Max value of top {n_top} latent channels across processor steps in selected region",
            figsize=ctx["figsize_lines"], dpi=ctx["dpi"]),
            title=f"Top {n_top} channels: maximum in the region at every processor step",
            meta={**meta, "Channels": ", ".join(map(str, top_idx))})
    with col2:
        show_figure("fig_hist_top", base_sig + (proc_step,), lambda: plot_histograms(
            {f"Channel {ch}": latent_p[:, ch] for ch in top_idx},
            style=style, colors=colors, xlabel="Latent value",
            title=f"Histogram of top {n_top} latent channels at processor step {proc_step} over globe",
            figsize=ctx["figsize_lines"], dpi=ctx["dpi"]),
            title=f"Top {n_top} channels: histogram over the globe (P = {proc_step})",
            meta={**meta, "Processor step (P)": proc_step, "Channels": ", ".join(map(str, top_idx))})
    st.caption(f"Line plot: maximum of each of the top {n_top} channels inside the region; "
               "the channels were selected at the final processor step.")

    st.markdown(f"### Global activations of top {n_top} latent channels")
    cols = st.columns(3)
    for i, ch in enumerate(top_idx):
        with cols[i % 3]:
            show_figure(f"fig_latents_{i}", base_sig + (proc_step, int(ch)), lambda ch=ch: plot_map(
                latent_p[:, ch], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
                title=f"Latent Channel {ch} Activations", circle=circle, region_nodes=indices,
                cbar_label="activation", figsize=ctx["figsize"], dpi=ctx["dpi"]),
                title=f"Latent channel {ch} (P = {proc_step})",
                meta={**meta, "Channel": f"{ch} (top channel no. {i + 1})", "Processor step (P)": proc_step})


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

    circle = _analysis_circle()
    style, sig = ctx["style"], (ss["step4_signature"], ctx["style"], circle is not None)
    meta = {**_region_meta(), "Processor step (P)": ss["step4_signature"][1],
            "Reference vector": COSINE_REFERENCES[ss["step4_signature"][2]]}
    col1, col2 = st.columns(2)
    with col1:
        show_figure("fig_S_c_topN", sig, lambda: plot_map(
            ss["cosine_sims_topN"], ctx["mesh_lat"], ctx["mesh_lon"], kind="cosine", style=style,
            title=f"Cosine Similarity of top {n_top} channels", circle=circle, vlim=1.0,
            region_nodes=ss["selected_nodes"], cbar_label="cosine similarity",
            figsize=ctx["figsize"], dpi=ctx["dpi"]),
            title=f"Cosine similarity of the top {n_top} channels",
            meta={**meta, "Channels compared": ", ".join(map(str, ss["top_channels_idx"]))})
    with col2:
        show_figure("fig_S_c", sig, lambda: plot_map(
            ss["cosine_sims_all"], ctx["mesh_lat"], ctx["mesh_lon"], kind="cosine", style=style,
            title="Cosine Similarity of all channels", circle=circle, vlim=1.0,
            region_nodes=ss["selected_nodes"], cbar_label="cosine similarity",
            figsize=ctx["figsize"], dpi=ctx["dpi"]),
            title="Cosine similarity of all channels", meta={**meta, "Channels compared": "all"})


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

    circle = _analysis_circle()
    style, sig = ctx["style"], (ss["step5_signature"], ctx["style"], circle is not None)
    scores, pca = ss["X_pca_all"], ss["pca_model"]
    meta = {**_region_meta(), "PCA fitted on": f"the region, processor step {ss['step5_signature'][1]}",
            "Number of PCs (C)": scores.shape[1]}
    st.markdown("### Global activations of principal components")
    cols = st.columns(3)
    for pc in range(scores.shape[1]):
        with cols[pc % 3]:
            show_figure(f"fig_pca_{pc}", sig + (pc,), lambda pc=pc: plot_map(
                scores[:, pc], ctx["mesh_lat"], ctx["mesh_lon"], kind="pca", style=style,
                title=f"PC {pc}", circle=circle, region_nodes=ss["selected_nodes"],
                cbar_label="PC score", figsize=ctx["figsize"], dpi=ctx["dpi"]),
                title=f"PC {pc} map (PCA)", meta={"Principal component": f"PC{pc}", **pc_summary(pca, pc), **meta})

    st.markdown("### Channels that make up each principal component")
    st.dataframe(ss["df_pca_loadings"], width="stretch", hide_index=True)
    st.caption(LOADINGS_CAPTION)


def _region_meta():
    """Settings of the confirmed region (for the PDF)."""
    ss = st.session_state
    return region_meta(float(ss["overlay_lat"]), float(ss["overlay_lon"]), float(ss["overlay_radius"]),
                       len(ss.get("selected_nodes", [])))


# =========================================================
# Time series versions of the steps
# =========================================================

def _step2_series(ctx):
    ss = st.session_state
    style, series = ctx["style"], ctx["series"]
    times = series["times"]
    section("Step 2: Select location", "step2")

    var, level, ldim = _variable_and_level(ss["era5_vars"])
    when = _map_settings()
    ss["export_meta_region"] = {"selected_var": var, "selected_level_value": level, "field_when": when}
    era = era5_series(ctx, var, level)
    lvl = f" {level:g} hPa" if level is not None else ""
    first = init_time(times[0]) if when == "init" else times[0]
    lat0, lon0, radius, region = map_picker(
        ctx["mesh_lat"], ctx["mesh_lon"], key="overlay",
        field={"data": (era["fit"] if when == "init" else era["flt"])[0], "lat": era["lat"], "lon": era["lon"]},
        field_label=(f"ERA5 {var}{lvl} at the initialisation of the first forecast ({first:%Y-%m-%d %H} UTC)"
                     if when == "init" else f"ERA5 {var}{lvl} at the first forecast time ({first:%Y-%m-%d %H} UTC)"),
    )
    circle = geodesic_circle(lat0, lon0, radius)
    ss["circle"] = circle

    fixed = ss.get("series_fixed_scale", True)
    level_txt = f", {ldim}={level:g}" if level is not None else ""
    units = f" [{era['units']}]" if era["units"] else ""
    vl_res = series_vlim(era["residual"], centred=True) if fixed else None
    sig = (series["id"], var, level, lat0, lon0, radius, style, fixed)
    meta = {"Meteorological variable": f"ERA5 {var}{lvl}", **region_meta(lat0, lon0, radius, len(region))}
    left_panel, left_title = _field_panel(ctx, circle)
    st.markdown("### The meteorological situation over time")
    viewer_hint()
    time_viewer("tv_era", times, [
        left_panel,
        lambda i: plot_map(
            era["residual"][i], era["lat"], era["lon"], kind="residual", style=style, circle=circle, vlim=vl_res,
            title=f"6-hour change of {var}{level_txt} ({init_time(times[i]):%H} → {times[i]:%H} UTC)",
            cbar_label=f"Δ {var}{units}", figsize=ctx["figsize"], dpi=ctx["dpi"]),
    ], sig, panel_titles=[left_title, f"6-hour change of {var}{lvl} (initialisation → forecast time)"],
        export=[(f"{left_title}, over time", {**meta, "Shown": FIELD_WHEN[when]}),
                (f"ERA5 {var}{lvl}: 6-hour change over time", {**meta, "Shown": "forecast time minus initialisation"})])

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
    section("Step 3: Extract latent data and first analysis", "step3_series")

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

    meta = {**_region_meta(), "Processor step (P)": series["step"], "Top channels ranked": SERIES_RANKING[rank]}
    st.markdown("### Top channels in the region over time")
    explain("series_region")
    ss.setdefault("series_region_stat", "max")
    stat = st.radio("Region statistic", list(REGION_STATS), format_func=REGION_STATS.get,
                    key="series_region_stat", horizontal=True)
    show_figure("fig_series_lines", (ss["step3_signature"], stat, style), lambda: plot_lines(
        times, {f"Channel {ch}": region_series(latent_region, ch, stat) for ch in top},
        style=style, colors=ctx["colors"], x_is_time=True, xlabel="Forecast time (UTC)",
        ylabel=f"Activation ({REGION_STATS[stat]})",
        title=f"Top {len(top)} channels in the region over time (processor step {series['step']})",
        figsize=(10, 3.6), dpi=ctx["dpi"]),
        title=f"Top {len(top)} channels in the region over time ({REGION_STATS[stat]})",
        meta={**meta, "Channels": ", ".join(map(str, top))}, width="content")

    st.markdown("### Channel maps over time")
    if ss.get("series_map_channel") not in top:
        ss["series_map_channel"] = top[0]
    ch = st.selectbox("Channel shown on the map", top, key="series_map_channel")
    fixed = ss.get("series_fixed_scale", True)
    vl = series_vlim(latents[:, :, ch], centred=True) if fixed else None
    circle = _analysis_circle()
    field_panel, field_title = _field_panel(ctx, circle)
    viewer_hint()
    time_viewer("tv_channel", times, [
        lambda i: plot_map(
            latents[i, :, ch], ctx["mesh_lat"], ctx["mesh_lon"], kind="channel", style=style,
            title=f"Latent channel {ch} · forecast {times[i]:%Y-%m-%d %H} UTC", circle=circle, vlim=vl,
            region_nodes=ss["selected_nodes"], cbar_label="activation", figsize=ctx["figsize"], dpi=ctx["dpi"]),
        field_panel,
    ], (ss["step3_signature"], ch, style, fixed, circle is not None),
        panel_titles=[f"Latent channel {ch} (P = {series['step']})", field_title],
        export=[(f"Latent channel {ch} (P = {series['step']}) over time", {**meta, "Channel": ch}), None])

    st.divider()
    region_meta = ss.get("export_meta_region", {})
    default_var = (region_meta.get("selected_var", "geopot"), region_meta.get("selected_level_value"))
    correlation_section(ctx, top, region=ss["selected_nodes"], circle=_analysis_circle(), key="corr",
                        default_var=default_var)


def _step4_series(ctx):
    ss = st.session_state
    section("Step 4: Cosine similarity over time", "series_tracking")
    ss["step4_done"] = tracking_section(ctx, ss["selected_nodes"], float(ss["overlay_lat"]),
                                        float(ss["overlay_lon"]), _analysis_circle(), key="track",
                                        where_meta=_region_meta(), top_channels=ss["top_channels_idx"])


def _step5_series(ctx):
    ss = st.session_state
    section("Step 5: PCA over time (EOF analysis)", "series_eof")
    ss["step5_done"] = eof_section(ctx, fit_nodes=ss["selected_nodes"], circle=_analysis_circle(),
                                   region=ss["selected_nodes"], key="eof", where_meta=_region_meta(),
                                   extra_panels=[_field_panel(ctx, _analysis_circle())])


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
    ss["emb_done"] = embedding_section(ctx, sources, latents, region=ss["selected_nodes"], circle=_analysis_circle(),
                                       times=times, key="emb")


# ---------------------------------------------------------
# Maps available for the paper figure
# ---------------------------------------------------------

def _paper_sources(ctx):
    ss = st.session_state
    cfg, series = ctx["model_cfg"], ctx["series"]
    lat, lon = ctx["mesh_lat"], ctx["mesh_lon"]
    region_circle = ss.get("circle")   # ERA5 maps always show the region
    circle = _analysis_circle()        # latent and analysis maps: as chosen in the sidebar
    src = {}

    meta = ss.get("export_meta_region", {})
    var, level = meta.get("selected_var"), meta.get("selected_level_value")
    if var:
        lvl = f"{level:g}hPa " if level is not None else ""
        left = "fit" if meta.get("field_when", "init") == "init" else "flt"
        if series:
            era = era5_series(ctx, var, level)
            fit = lambda i: era[left][i]  # noqa: E731
            res = lambda i: era["residual"][i]  # noqa: E731
            glat, glon = era["lat"], era["lon"]
        else:
            pair = load_era5_pair(cfg, ss["selected_flt_time"], var, level)
            fit = lambda i: pair[left]  # noqa: E731
            res = lambda i: pair["residual"]  # noqa: E731
            glat, glon = pair["lat"], pair["lon"]
        src[f"ERA5 {lvl}{var}"] = {"title": f"{lvl}{var}", "panel": lambda i: dict(
            values=fit(i), lat=glat, lon=glon, kind="field", circle=region_circle)}
        src[f"ERA5 {lvl}{var} residual"] = {"title": f"{lvl}{var} residual", "panel": lambda i: dict(
            values=res(i), lat=glat, lon=glon, kind="residual", circle=region_circle)}

    if ss.get("step3_done"):
        latents = series["latents"] if series else full_latent_at_step(ctx, ss.get("selected_proc_step", 10))[None]
        for ch in [int(c) for c in ss["top_channels_idx"]]:
            src[f"Channel {ch}"] = {"title": f"Channel {ch}", "panel": lambda i, ch=ch: dict(
                values=latents[i if series else 0, :, ch], lat=lat, lon=lon, kind="channel", circle=circle)}

    if ss.get("step4_done"):
        if series and ss.get("track"):
            tr = ss["track"]
            t_lat, t_lon = lat[tr["nodes"]], lon[tr["nodes"]]
            show_track = ss.get("track_show", True)
            src["Cosine similarity over time"] = {"title": "Cosine similarity", "panel": lambda i: dict(
                values=tr["maps"][i], lat=lat, lon=lon, kind="cosine", vlim=1.0, circle=circle,
                track=(t_lat[: i + 1], t_lon[: i + 1]) if show_track else None)}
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
