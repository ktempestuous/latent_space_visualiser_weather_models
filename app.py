# app.py — entry point of the AI weather model latent space visualiser.
#
# Page setup, top control bar, the shared sidebar data panel (Step 1) and the
# hand-off to the chosen view (views/guided.py, views/explorer.py).

from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "assets"


def logo_file(kind):
    """assets/<kind>-dark.png or <kind>-light.png ("logo" or "icon"), matching the active light/dark theme.
    Streamlit reports the theme on every rerun, so after a theme switch the logo follows at the next click."""
    theme = "dark" if st.context.theme.type == "dark" else "light"
    return str(ASSETS / f"{kind}-{theme}.png")


st.set_page_config(page_title="AI weather model latent space visualiser", page_icon=logo_file("icon"), layout="wide")

import base64  # noqa: E402
import io  # noqa: E402

from PIL import Image  # noqa: E402

from app_config import APP_DEFAULTS, MODELS, PAPER_CASES, PAPER_SETTINGS  # noqa: E402
from data_loading import (  # noqa: E402
    available_times,
    era5_variables,
    expected_latent_files,
    load_latent_series,
    mesh_latlon,
)
import export_pdf  # noqa: E402
from explanations import APP_SUBTITLE, GLOSSARY, HOW_TO_USE, SECTIONS  # noqa: E402
from plotting import PLOT_COLORS  # noqa: E402
from ui_components import (  # noqa: E402
    FORECAST_STEP_HOURS,
    MODE_LABELS,
    SERIES_INTERVALS,
    apply_paper_case,
    apply_url_settings,
    clear_figures,
    export_section,
    init_time,
    series_time_picker,
    share_link,
    single_time_picker,
    tip,
    top_controls,
    workflow_status,
    write_url_settings,
)
from views import explorer, guided  # noqa: E402

VIEWS = {"guided": guided, "explorer": explorer}

Image.MAX_IMAGE_PIXELS = None  # disable decompression bomb check


@st.cache_data(show_spinner=False)
def image_data_uri(path, height_px):
    """A small PNG copy of an image as a data URI, to place it inside HTML (the logo beside the title)."""
    with Image.open(path) as im:
        im = im.resize((round(im.width * height_px / im.height), height_px), Image.LANCZOS)
        buffer = io.BytesIO()
        im.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------
st.logo(logo_file("logo"), size="large", icon_image=logo_file("icon"))
st.markdown(
    """
    <style>
    .main h1 { margin-bottom: 0.2rem; }
    .main h2 { margin-top: 1.2rem; margin-bottom: 0.4rem; }
    .main p { line-height: 1.6; }
    /* Light/dark mode is Streamlit's own theme (.streamlit/config.toml). The dark theme's accent colour is
       light (cream), so text on primary buttons must be dark there; light-dark() follows the active theme. */
    [data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-primary"] * {
        color: light-dark(#FFFFFF, #102019) !important;
    }
    /* Keep the white tick of checked boxes visible in both themes */
    [data-baseweb="checkbox"]:has(input:checked) > span {
        background-color: #5E7F65 !important; border-color: #5E7F65 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div style='display: flex; align-items: center; justify-content: center; gap: 1rem; flex-wrap: wrap;
                margin-bottom: 0.2rem;'>
        <img src='{image_data_uri(logo_file("logo"), 160)}' alt='' style='height: 5rem;'>
        <h1 style='text-align: center; margin: 0; padding: 0;'>AI weather model latent space visualiser</h1>
    </div>
    <p style='text-align: center; font-size: 1.15rem; opacity: 0.75; margin-top: 0;'>{APP_SUBTITLE}</p>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
export_pdf.start_run()  # plots register themselves for "Save plots as PDF" during this run

_, help_col = st.columns([6, 1])
with help_col.popover("ⓘ How to use", width="stretch"):
    st.markdown(HOW_TO_USE)
    st.markdown("#### Glossary")
    st.markdown(GLOSSARY)

# Settings from a shared link (first run only) and from "Reproduce a paper case"
apply_url_settings(MODELS)
pending_case = ss.pop("_pending_preset", None)
if pending_case in PAPER_CASES:
    apply_paper_case(PAPER_CASES[pending_case], PAPER_SETTINGS)

# "Analyse this time on its own" (from a date viewer): switch to single time and load it
pending_time = ss.pop("_pending_single_time", None)
if pending_time is not None:
    ss["time_mode"] = ss["_time_mode_last"] = "single"
    ss["flt_date"], ss["flt_hour"] = pending_time.date(), pending_time.hour
    ss["_auto_load"] = True

mode, time_mode, style = top_controls(modes=("guided", "explorer"), time_modes=("single", "series"))

# ---------------------------------------------------------
# SIDEBAR: PAPER CASES, STEP 1 — MODEL, TIME, LOAD
# ---------------------------------------------------------
if PAPER_SETTINGS["model"] in MODELS:
    with st.sidebar.expander("📖 Reproduce a paper case"):
        st.caption(SECTIONS["presets"]["what"] + " " + SECTIONS["presets"]["how"])
        st.selectbox("Case", list(PAPER_CASES), format_func=lambda c: PAPER_CASES[c]["label"],
                     key="paper_case", label_visibility="collapsed")
        st.button("Apply", key="apply_paper_case", on_click=lambda: ss.update(_pending_preset=ss["paper_case"]))

st.sidebar.markdown("## Step 1 Settings")
model_key = st.sidebar.selectbox("Select model", list(MODELS), format_func=lambda k: MODELS[k]["label"],
                                 key="selected_model", help=tip("model"))
model_cfg = MODELS[model_key]

all_times = available_times(model_cfg)
if not all_times:
    st.error(
        "No latent files found. Check paths.json and make sure latent_dir "
        f"contains files named like {expected_latent_files(model_cfg)}"
    )
    st.stop()

mesh_lat, mesh_lon = mesh_latlon(model_cfg["graph_coords_filepath"])
p_max = model_cfg["latent"]["processor_step_max"]

if time_mode == "single":
    selected_time = single_time_picker(all_times, key="flt")
    series_times = None
else:
    st.sidebar.markdown("**Time series**", help=SECTIONS["series_select"]["what"])
    bytes_per_time = len(mesh_lat) * APP_DEFAULTS["latent_dim"] * 4
    series_times = series_time_picker(all_times, bytes_per_time, key="series")
    ss.setdefault("series_step", p_max)
    st.sidebar.slider("Processor step for the series (P)", 0, p_max, key="series_step", help=tip("proc_step"))
    ss.setdefault("series_fixed_scale", True)
    st.sidebar.toggle("Same colour scale for all times", key="series_fixed_scale",
                      help="Use one colour scale for every frame, so colours can be compared between times.")
    selected_time = series_times[0] if series_times else None

use_translator = st.sidebar.checkbox("Use translator", value=model_cfg["latent"]["use_translator_default"],
                                     key="use_translator_widget", help=tip("translator"))
ss.setdefault("N_top", APP_DEFAULTS["default_n_top"])
st.sidebar.slider("Number of top channels", min_value=3, max_value=18, step=3, key="N_top", help=tip("n_top"))


def _reset_results():
    guided.reset_after(1)
    explorer.reset()
    clear_figures()
    ss.pop("_frames", None)


load_clicked = st.sidebar.button("Load data", type="primary", disabled=selected_time is None, key="load_data")
if load_clicked:
    ss.pop("_preset_info", None)
if (load_clicked or ss.pop("_auto_load", False)) and selected_time is not None:
    _reset_results()
    ss["selected_flt_time"] = selected_time
    ss["use_translator"] = use_translator
    ss["loaded_model"] = model_key
    ss["loaded_time_mode"] = time_mode
    ss["series"] = None
    try:
        with st.spinner("Loading ERA5 data..."):
            ss["era5_vars"] = era5_variables(model_cfg, selected_time)
        if time_mode == "series":
            bar = st.progress(0.0, text="Loading latent time series...")
            latents = load_latent_series(
                model_cfg, series_times, int(ss["series_step"]), use_translator, APP_DEFAULTS["batch_num"],
                progress=lambda done, total: bar.progress(done / total, text=f"Loading latent time series... {done}/{total}"),
            )
            bar.empty()
            ss["series"] = {
                "times": series_times,
                "step": int(ss["series_step"]),
                "interval": int(ss["series_interval"]),
                "latents": latents,  # (times, nodes, latent_dim)
                "id": f"{model_key}|{series_times[0]}|{series_times[-1]}|{len(series_times)}|{ss['series_step']}|{use_translator}",
            }
        ss["era5_ready"] = True
    except (FileNotFoundError, ValueError, KeyError) as err:
        ss["era5_ready"] = False
        st.error(f"Data could not be loaded: {err}")

if ss.get("era5_ready") and (ss.get("loaded_model") != model_key or ss.get("loaded_time_mode") != time_mode):
    what = "model" if ss.get("loaded_model") != model_key else "time mode"
    st.warning(f"You changed the {what} – press **Load data** to load it.")
    ss["era5_ready"] = False
    _reset_results()

# ---------------------------------------------------------
# MAIN AREA
# ---------------------------------------------------------
ctx = {
    "model_cfg": model_cfg,
    "time_mode": time_mode,
    "series": ss.get("series") if time_mode == "series" else None,
    "style": style,
    "colors": PLOT_COLORS,
    "mesh_lat": mesh_lat,
    "mesh_lon": mesh_lon,
    "batch_num": APP_DEFAULTS["batch_num"],
    "latent_dim": APP_DEFAULTS["latent_dim"],
    "figsize": APP_DEFAULTS["figsize"],
    "figsize_hist": APP_DEFAULTS["figsize_hist"],
    "figsize_lines": APP_DEFAULTS["figsize_lines"],
    "dpi": APP_DEFAULTS["dpi"],
}

view = VIEWS[mode]
workflow_status(view.status())
if ss.get("_preset_info") and ss.get("era5_ready") and mode == "guided":
    st.info(f"📖 Paper case loaded: {ss['_preset_info']}. Press **Use selected area** in Step 2, "
            "then the buttons of the following steps.")
view.render(ctx)


def common_metadata():
    """Settings shared by every plot, printed in the PDF."""
    meta = {"Model": model_cfg["label"], "Analysis": MODE_LABELS[mode]}
    if ctx["series"]:
        times = ctx["series"]["times"]
        meta["Forecast times"] = (f"{len(times)} times, {times[0]:%Y-%m-%d %H} → {times[-1]:%Y-%m-%d %H} UTC, "
                                  f"every {SERIES_INTERVALS.get(ctx['series']['interval'], '?')}")
        meta["Initialisation"] = f"{FORECAST_STEP_HOURS} h before each forecast time"
        meta["Processor step (P)"] = ctx["series"]["step"]
    elif ss.get("selected_flt_time") is not None:
        t = ss["selected_flt_time"]
        meta["Forecast time"] = f"{t:%Y-%m-%d %H:%M} UTC"
        meta["Initialisation"] = f"{init_time(t):%Y-%m-%d %H:%M} UTC ({FORECAST_STEP_HOURS}-hour forecast)"
    meta["Translator"] = "on" if ss.get("use_translator") else "off"
    meta["Plot style"] = style
    return meta


if ss.get("era5_ready"):
    st.divider()
    first = ctx["series"]["times"][0] if ctx["series"] else ss["selected_flt_time"]
    export_section(common_metadata(), file_stem=f"latent_plots_{model_key}_{first:%Y%m%d%H}")
url_params = write_url_settings(mode, time_mode, style, model_key)

# ---------------------------------------------------------
# SIDEBAR (bottom): shareable link and light/dark mode
# ---------------------------------------------------------
st.sidebar.divider()
with st.sidebar.expander("🔗 Share this view"):
    st.caption(SECTIONS["share"]["what"])
    st.code(share_link(url_params), language=None, wrap_lines=True)
st.sidebar.caption("🌓 **Light or dark mode:** open the ⋮ menu at the top right of the page → *Settings* → "
                   "choose the app theme.")
