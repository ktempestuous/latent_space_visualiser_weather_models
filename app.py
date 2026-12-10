# app.py — entry point of the AI weather model latent space visualiser.
#
# Page setup, top control bar, the shared sidebar data panel (Step 1) and the
# hand-off to the chosen view (views/guided.py, views/explorer.py).

import streamlit as st

st.set_page_config(page_title="AI weather model latent space visualiser", layout="wide")

from PIL import Image  # noqa: E402

from app_config import APP_DEFAULTS, MODELS  # noqa: E402
from data_loading import available_times, era5_variables, expected_latent_files, mesh_latlon  # noqa: E402
from explanations import APP_SUBTITLE, GLOSSARY, HOW_TO_USE  # noqa: E402
from ui_components import (  # noqa: E402
    THEMES,
    apply_theme_css,
    clear_figures,
    single_time_picker,
    tip,
    top_controls,
    workflow_status,
)
from views import explorer, guided  # noqa: E402

VIEWS = {"guided": guided, "explorer": explorer}

Image.MAX_IMAGE_PIXELS = None  # disable decompression bomb check

# ---------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .main h1 { margin-bottom: 0.2rem; }
    .main h2 { margin-top: 1.2rem; margin-bottom: 0.4rem; }
    .main p { line-height: 1.6; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <h1 style='text-align: center; margin-bottom: 0.2rem;'>AI weather model latent space visualiser</h1>
    <p style='text-align: center; font-size: 1.15rem; color: #666; margin-top: 0;'>{APP_SUBTITLE}</p>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
ss.setdefault("theme_mode", "light")
theme = THEMES[ss["theme_mode"]]
apply_theme_css(theme)

_, help_col = st.columns([6, 1])
with help_col.popover("ⓘ How to use", width="stretch"):
    st.markdown(HOW_TO_USE)
    st.markdown("#### Glossary")
    st.markdown(GLOSSARY)

mode, time_mode, style = top_controls(modes=("guided", "explorer"), time_modes=("single",))

# ---------------------------------------------------------
# SIDEBAR: STEP 1 — MODEL, TIME, LOAD
# ---------------------------------------------------------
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

selected_time = single_time_picker(all_times, key="flt")
use_translator = st.sidebar.checkbox("Use translator", value=model_cfg["latent"]["use_translator_default"],
                                     key="use_translator_widget", help=tip("translator"))
ss.setdefault("N_top", APP_DEFAULTS["default_n_top"])
st.sidebar.slider("Number of top channels", min_value=3, max_value=18, step=3, key="N_top", help=tip("n_top"))

if st.sidebar.button("Load data", type="primary"):
    guided.reset_after(1)
    explorer.reset()
    clear_figures()
    ss["selected_flt_time"] = selected_time
    ss["use_translator"] = use_translator
    ss["loaded_model"] = model_key
    with st.spinner("Loading ERA5 data..."):
        try:
            ss["era5_vars"] = era5_variables(model_cfg, selected_time)
            ss["era5_ready"] = True
        except (FileNotFoundError, ValueError) as err:
            ss["era5_ready"] = False
            st.error(f"ERA5 data could not be loaded: {err}")

if ss.get("era5_ready") and ss.get("loaded_model") != model_key:
    st.warning("You changed the model – press **Load data** to load it.")
    ss["era5_ready"] = False
    guided.reset_after(1)
    explorer.reset()

# ---------------------------------------------------------
# MAIN AREA
# ---------------------------------------------------------
mesh_lat, mesh_lon = mesh_latlon(model_cfg["graph_coords_filepath"])
ctx = {
    "model_cfg": model_cfg,
    "style": style,
    "theme": theme,
    "colors": theme["plot_cat"],
    "mesh_lat": mesh_lat,
    "mesh_lon": mesh_lon,
    "batch_num": APP_DEFAULTS["batch_num"],
    "latent_dim": APP_DEFAULTS["latent_dim"],
    "figsize": APP_DEFAULTS["figsize"],
    "figsize_hist": APP_DEFAULTS["figsize_hist"],
    "dpi": APP_DEFAULTS["dpi"],
}

view = VIEWS[mode]
workflow_status(view.status())
view.render(ctx)

# ---------------------------------------------------------
# SIDEBAR: THEME (last, so the analysis settings stay on top)
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.radio("Theme", options=["light", "dark"], key="theme_mode", horizontal=True)
