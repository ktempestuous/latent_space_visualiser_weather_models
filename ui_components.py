# ui_components.py
#
# Reusable Streamlit building blocks: theme, section headers with explanations,
# cached figure display, PDF export, the top control bar, time pickers and the
# clickable map picker.

import base64
import io

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from streamlit_folium import st_folium

from analysis import KM_PER_DEG, nodes_within_radius
from explanations import SECTIONS, TOOLTIPS
from plotting import CENTRED, CMAPS, _regular_grid_image, fig_to_png

THEMES = {
    "light": {
        "background": "#FBF8F1",
        "secondary_background": "#F3EEE3",
        "sidebar_background": "#F6F1E6",
        "text": "#1C241D",
        "muted_text": "#5E6A5F",
        "primary": "#5E7F65",
        "primary_text": "#F8F6EF",
        "border": "#DDD5C7",
        "code_bg": "#ECE7DC",
        "font_body": "Inter, sans-serif",
        "font_heading": "Inter, sans-serif",
        "font_code": "JetBrains Mono, monospace",
        "plot_seq": ["#F8F6EF", "#E7EFD9", "#C9D8B6", "#8FAA7A", "#5E7F65"],
        "plot_cat": ["#5E7F65", "#7FA37F", "#A3B18A", "#D9CBB3", "#8C6F5A"],
        "plot_div": "BrBG",
        "checkbox_tick": "#1C241D",
    },
    "dark": {
        "background": "#102019",
        "secondary_background": "#1A2B22",
        "sidebar_background": "#0D1813",
        "text": "#F3EBDD",
        "muted_text": "#CDBFA8",
        "primary": "#E6D8BE",
        "primary_text": "#102019",
        "border": "#314238",
        "code_bg": "#16241D",
        "font_body": "Inter, sans-serif",
        "font_heading": "Inter, sans-serif",
        "font_code": "JetBrains Mono, monospace",
        "plot_seq": ["#16241D", "#35523A", "#5E7F65", "#8FAA7A", "#E6D8BE"],
        "plot_cat": ["#E6D8BE", "#A3B18A", "#7FA37F", "#5E7F65", "#8C6F5A"],
        "plot_div": "BrBG",
        "checkbox_tick": "#102019",
    },
}

def apply_theme_css(theme: dict):
    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background-color: {theme["background"]};
            color: {theme["text"]};
            font-family: {theme["font_body"]};
        }}

        /* Main content area */
        [data-testid="stAppViewContainer"] > .main {{
            background-color: {theme["background"]};
        }}

        /* Remove the dark top header/banner area */
        [data-testid="stHeader"] {{
            background: {theme["background"]};
            border-bottom: 1px solid {theme["border"]};
        }}

        /* Toolbar area near the top */
        [data-testid="stToolbar"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background-color: {theme["sidebar_background"]};
        }}

        h1, h2, h3, h4, h5, h6 {{
            color: {theme["text"]};
            font-family: {theme["font_heading"]};
        }}

        p, label, .stMarkdown, .stText {{
            color: {theme["text"]};
            letter-spacing: 0.01em;
        }}

        code, pre {{
            font-family: {theme["font_code"]} !important;
            background-color: {theme["code_bg"]} !important;
            color: {theme["text"]} !important;
            border-radius: 0.4rem;
        }}

        .stButton > button,
        .stDownloadButton > button {{
            background-color: {theme["primary"]} !important;
            color: {theme["primary_text"]} !important;
            border: 1px solid {theme["primary"]} !important;
            border-radius: 0.5rem;
        }}

        /* Force ALL nested text elements */
        .stButton > button *,
        .stDownloadButton > button * {{
            color: {theme["primary_text"]} !important;
            fill: {theme["primary_text"]} !important;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            filter: brightness(0.95);
        }}

        /* Inputs / selects */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div {{
            background-color: {theme["secondary_background"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
        }}

        /* Text inside select boxes */
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {{
            color: {theme["text"]} !important;
        }}

        input, textarea {{
            color: {theme["text"]} !important;
            background-color: {theme["secondary_background"]} !important;
        }}

        /* Dropdown menu popover */
        [role="listbox"] {{
            background-color: {theme["secondary_background"]} !important;
            border: 1px solid {theme["border"]} !important;
        }}

        [role="option"] {{
            background-color: {theme["secondary_background"]} !important;
            color: {theme["text"]} !important;
        }}

        [role="option"]:hover {{
            background-color: {theme["background"]} !important;
        }}

        .stSlider, .stNumberInput, .stTextInput, .stSelectbox, .stMultiSelect {{
            color: {theme["text"]};
        }}

        /* Checkbox / radio clarity */
        [data-testid="stCheckbox"] label,
        [data-testid="stRadio"] label {{
            color: {theme["text"]} !important;
        }}

        /* Checkbox box */
        [data-testid="stCheckbox"] div[role="checkbox"] {{
            background-color: {theme["secondary_background"]} !important;
            border: 1px solid {theme["border"]} !important;
        }}

        /* Checked state */
        [data-testid="stCheckbox"] div[aria-checked="true"] {{
            background-color: {theme["primary"]} !important;
            border: 1px solid {theme["primary"]} !important;
        }}

        /* The tick (SVG) */
        [data-testid="stCheckbox"] svg {{
            stroke: {theme["checkbox_tick"]} !important;
            fill: {theme["checkbox_tick"]} !important;
        }}

        [data-testid="stCheckbox"] input,
        [data-testid="stRadio"] input {{
            accent-color: {theme["primary"]};
        }}

        /* Dataframe / table styling */
        .stDataFrame, .stTable {{
            border: 1px solid {theme["border"]};
            border-radius: 0.5rem;
            background-color: {theme["background"]};
        }}

        [data-testid="stDataFrame"] {{
            background-color: {theme["background"]} !important;
        }}

        [data-testid="stDataFrame"] div {{
            color: {theme["text"]} !important;
        }}

        table {{
            background-color: {theme["background"]} !important;
            color: {theme["text"]} !important;
        }}

        thead tr th {{
            background-color: {theme["secondary_background"]} !important;
            color: {theme["text"]} !important;
        }}

        tbody tr td {{
            background-color: {theme["background"]} !important;
            color: {theme["text"]} !important;
        }}

        hr {{
            border-color: {theme["border"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    



# =========================================================
# Section headers with explanations
# =========================================================

def section_card(title, subtitle=None):
    st.markdown(
        f"""
        <div style="
            padding: 1.2rem 1.4rem;
            border-radius: 12px;
            border: 1px solid rgba(128,128,128,0.25);
            background-color: rgba(128,128,128,0.06);
            margin-top: 1rem;
            margin-bottom: 1rem;
        ">
            <h2 style="margin-bottom: 0.6rem;">{title}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if subtitle:
        st.markdown(subtitle)


def explain(key):
    """'What this shows' line plus a 'How to read it' expander for a section."""
    text = SECTIONS[key]
    st.markdown(f"**What this shows:** {text['what']}")
    if text.get("how"):
        with st.expander("How to read it"):
            st.markdown(text["how"])


def section(title, key=None):
    section_card(title)
    if key:
        explain(key)


def tip(name):
    return TOOLTIPS.get(name)


# =========================================================
# Top control bar and workflow status
# =========================================================

def _keep_selection(key):
    """Segmented controls can be deselected; restore the previous choice instead."""
    if st.session_state.get(key) is None:
        st.session_state[key] = st.session_state.get(f"_{key}_last")
    st.session_state[f"_{key}_last"] = st.session_state[key]


def choice(label, options, key, labels, default, help=None, container=st):
    st.session_state.setdefault(key, default)
    st.session_state.setdefault(f"_{key}_last", st.session_state[key])
    value = container.segmented_control(
        label, options, format_func=lambda o: labels[o], key=key, help=help,
        on_change=_keep_selection, args=(key,),
    )
    return value or st.session_state[f"_{key}_last"]


MODE_LABELS = {"guided": "Guided region analysis", "explorer": "Channel explorer"}
TIME_LABELS = {"single": "Single time", "series": "Time series"}
STYLE_LABELS = {"detailed": "Detailed", "paper": "Paper"}


def top_controls(modes=("guided", "explorer"), time_modes=("single", "series")):
    """Mode, time and plot-style switches at the top of the page."""
    c1, c2, c3 = st.columns([2.2, 1.6, 1.2])
    mode = choice("Analysis", list(modes), "mode", MODE_LABELS, modes[0], tip("mode"), c1)
    time_mode = choice("Time", list(time_modes), "time_mode", TIME_LABELS, time_modes[0], tip("time_mode"), c2)
    style = choice("Plot style", ["detailed", "paper"], "plot_style", STYLE_LABELS, "detailed", tip("plot_style"), c3)
    return mode, time_mode, style


def workflow_status(steps):
    """steps: list of (label, done)."""
    st.markdown("  ".join(f"{'✅' if done else '⬜'} {label}" for label, done in steps))


# =========================================================
# Figures: render once, show as cached PNG, collect for export
# =========================================================

def show_figure(key, signature, build, *, export=True, caption=None):
    """
    Show a figure built by build() (a matplotlib Figure). The PNG is cached under
    `key` and only rebuilt when `signature` changes, so reruns are fast.
    """
    cache = st.session_state.setdefault("_fig_cache", {})
    entry = cache.get(key)
    if entry is None or entry[0] != signature:
        cache[key] = (signature, fig_to_png(build()))
    png = cache[key][1]
    st.image(png, caption=caption, width="stretch")
    if export:
        st.session_state.setdefault("export_pngs", {})[key] = png
    return png


def clear_figures(prefixes=None):
    """Forget cached/exported figures (all, or those whose key starts with a prefix)."""
    for store in ("_fig_cache", "export_pngs"):
        d = st.session_state.get(store, {})
        for k in list(d):
            if prefixes is None or any(k.startswith(p) for p in prefixes):
                del d[k]


def build_pdf(metadata_lines, tables=(), keys=None):
    """PDF bytes: metadata page, the exported figures (in display order) and tables."""
    from plotting import dataframe_page, text_page

    pages = [Image.open(io.BytesIO(fig_to_png(text_page(metadata_lines, "AI weather model latent space visualiser export"))))]
    pngs = st.session_state.get("export_pngs", {})
    for k in keys if keys is not None else pngs:
        if k in pngs:
            pages.append(Image.open(io.BytesIO(pngs[k])))
    for title, df in tables:
        if df is not None and len(df):
            pages.append(Image.open(io.BytesIO(fig_to_png(dataframe_page(df, title)))))
    pages = [p.convert("RGB") for p in pages]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=100)
    return buf.getvalue()


# =========================================================
# Time pickers
# =========================================================

def single_time_picker(all_times, key="flt", container=None):
    """Date + hour picker restricted to times with data. Returns a UTC Timestamp."""
    container = container or st.sidebar
    ss = st.session_state
    dates = sorted({t.date() for t in all_times})
    date_key, hour_key = f"{key}_date", f"{key}_hour"
    if ss.get(date_key) is None or not (dates[0] <= ss[date_key] <= dates[-1]):
        ss[date_key] = dates[0]
    d = container.date_input("Forecast date (UTC)", min_value=dates[0], max_value=dates[-1],
                             key=date_key, help=tip("date"))
    hours = sorted({t.hour for t in all_times if t.date() == d})
    if not hours:
        nearest = min(dates, key=lambda x: abs((x - d).days))
        container.warning(f"No data on {d}. Using the nearest date with data: {nearest}.")
        d = nearest
        hours = sorted({t.hour for t in all_times if t.date() == d})
    if ss.get(hour_key) not in hours:
        ss[hour_key] = hours[0]
    h = container.selectbox("Forecast hour (UTC)", hours, format_func=lambda x: f"{x:02d}:00",
                            key=hour_key, help=tip("hour"))
    return pd.Timestamp(d.year, d.month, d.day, h, tz="UTC")


# =========================================================
# Clickable map picker
# =========================================================

MERCATOR_LAT_LIMIT = 85.0


def _field_overlay_url(data, lat, lon, kind):
    """Colour a lat/lon field and reproject its rows to Web Mercator for a Leaflet overlay."""
    image, extent = _regular_grid_image(data, lat, lon)
    step = max(1, image.shape[1] // 720)  # keep the overlay light
    image = image[::step, ::step]
    n_rows = image.shape[0]
    src_lat = np.linspace(extent[3], extent[2], n_rows)  # descending
    y_max = np.log(np.tan(np.pi / 4 + np.radians(MERCATOR_LAT_LIMIT) / 2))
    target_lat = np.degrees(np.arctan(np.sinh(np.linspace(y_max, -y_max, n_rows))))
    rows = np.clip(np.searchsorted(-src_lat, -target_lat), 0, n_rows - 1)
    image = image[rows]
    cmap = plt.get_cmap(CMAPS.get(kind, "viridis"))
    if kind in CENTRED:
        vmax = float(np.nanmax(np.abs(image))) or 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    else:
        norm = plt.Normalize(np.nanmin(image), np.nanmax(image))
    rgba = (cmap(norm(image)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def map_picker(mesh_lat, mesh_lon, *, key="overlay", field=None, field_kind="field",
               show_radius=True, default=(0.0, 0.0, 2.0), height=430):
    """
    Folium map: click to set a point (and radius). Values live in
    st.session_state[f"{key}_lat"], [f"{key}_lon"], [f"{key}_radius"].
    field: optional dict with "data", "lat", "lon" drawn semi-transparently.
    Returns (lat, lon, radius_deg, region_nodes).
    """
    ss = st.session_state
    lat_key, lon_key, rad_key = f"{key}_lat", f"{key}_lon", f"{key}_radius"
    ss.setdefault(lat_key, default[0])
    ss.setdefault(lon_key, default[1])
    ss.setdefault(rad_key, default[2])
    # Apply a click from the previous run before the coordinate widgets are created
    pending = ss.pop(f"{key}_pending", None)
    if pending is not None:
        ss[lat_key], ss[lon_key] = pending

    col_map, col_ctrl = st.columns([3, 1.2])
    with col_ctrl:
        if show_radius:
            st.slider("Radius (degrees)", 0.5, 30.0, step=0.5, key=rad_key, help=tip("radius"))
            st.caption(f"≈ {ss[rad_key] * KM_PER_DEG:,.0f} km")
        show_field = field is not None and st.toggle("Show weather field on map", value=True,
                                                     key=f"{key}_show_field", help=tip("show_field"))
        with st.expander("Exact coordinates"):
            st.number_input("Latitude (-90 → 90)", -90.0, 90.0, step=0.5, key=lat_key, help=tip("lat"))
            st.number_input("Longitude (-180 → 180)", -180.0, 180.0, step=0.5, key=lon_key, help=tip("lon"))

    lat0, lon0, radius = float(ss[lat_key]), float(ss[lon_key]), float(ss[rad_key])
    region = nodes_within_radius(mesh_lat, mesh_lon, lat0, lon0, radius) if show_radius else np.array([], int)

    with col_ctrl:
        if show_radius:
            st.metric("Mesh nodes in region", len(region))
        st.caption("Click on the map to move the centre.")

    with col_map:
        m = folium.Map(location=[20, 0], zoom_start=1, min_zoom=1, tiles="Esri.WorldGrayCanvas",
                       world_copy_jump=True)
        if show_field:
            folium.raster_layers.ImageOverlay(
                image=_field_overlay_url(field["data"], field["lat"], field["lon"], field_kind),
                bounds=[[-MERCATOR_LAT_LIMIT, -180], [MERCATOR_LAT_LIMIT, 180]],
                opacity=0.55, interactive=False, zindex=1,
            ).add_to(m)
        fg = folium.FeatureGroup(name="selection")
        if show_radius:
            folium.Circle([lat0, lon0], radius=radius * KM_PER_DEG * 1000, color="black", weight=2,
                          fill=True, fill_opacity=0.08).add_to(fg)
            for i in region[:3000]:
                folium.CircleMarker([float(mesh_lat[i]), float(mesh_lon[i])], radius=2, color="#5E7F65",
                                    fill=True, fill_opacity=1, weight=0).add_to(fg)
        folium.Marker([lat0, lon0], tooltip=f"{lat0:.2f}°, {lon0:.2f}°").add_to(fg)
        out = st_folium(m, key=f"{key}_map", height=height, use_container_width=True,
                        feature_group_to_add=fg, returned_objects=["last_clicked"], wrap_longitude=True)

    click = (out or {}).get("last_clicked")
    if click and click != ss.get(f"{key}_last_click"):
        ss[f"{key}_last_click"] = click
        ss[f"{key}_pending"] = (round(float(click["lat"]), 2),
                                round(((float(click["lng"]) + 180) % 360) - 180, 2))
        st.rerun()

    return lat0, lon0, radius, region
