# ui_components.py
#
# Reusable Streamlit building blocks: section headers with explanations, cached
# figure display, "Save plots as PDF", the top control bar, time pickers, the
# clickable map picker and shareable links. Light/dark mode is Streamlit's own
# theme (.streamlit/config.toml), switched in the app menu (⋮ → Settings).
# The date viewer for time series lives in time_player.py.

import base64
import io
from urllib.parse import urlencode

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from streamlit_folium import st_folium

import export_pdf
from analysis import KM_PER_DEG, nodes_within_radius
from explanations import SECTIONS, TOOLTIPS
from plotting import CENTRED, CMAPS, _regular_grid_image, fig_to_png

FORECAST_STEP_HOURS = 6  # the model forecasts 6 hours ahead of its initialisation


def init_time(t):
    """Initialisation time of the forecast that is valid at forecast time t."""
    return t - pd.Timedelta(hours=FORECAST_STEP_HOURS)


def forecast_text(t):
    """Short description of a forecast step, e.g. for titles and the PDF."""
    return f"forecast time {t:%Y-%m-%d %H:%M} UTC (initialised {init_time(t):%Y-%m-%d %H:%M} UTC)"


def fmt_latlon(lat, lon):
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"


def region_meta(lat, lon, radius, n_nodes):
    """Region settings for the PDF."""
    return {"Region centre": fmt_latlon(lat, lon),
            "Region radius": f"{radius:g}° (≈ {radius * KM_PER_DEG:,.0f} km)",
            "Mesh nodes in region": n_nodes}


def loaded_banner(ctx):
    """What was loaded, and which time the maps refer to."""
    ss = st.session_state
    label, series = ctx["model_cfg"]["label"], ctx["series"]
    if series:
        times = series["times"]
        st.success(f"Loaded **{label}**: {len(times)} forecast times from {times[0]:%Y-%m-%d %H} to "
                   f"{times[-1]:%Y-%m-%d %H} UTC (each forecast starts {FORECAST_STEP_HOURS} h earlier), "
                   f"processor step P = {series['step']}.")
    else:
        t = ss["selected_flt_time"]
        st.success(f"Loaded **{label}** for the forecast time **{t:%Y-%m-%d %H:%M} UTC**. The model starts "
                   f"{FORECAST_STEP_HOURS} h earlier, at {init_time(t):%Y-%m-%d %H:%M} UTC (initialisation).")
    with st.expander("🕒 Which time does each map show?"):
        st.markdown(SECTIONS["times"]["how"])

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


def viewer_hint():
    """One-line help for the date viewer (shown once above the first viewer of a section)."""
    st.caption(SECTIONS["series_viewer"]["what"])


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

def show_figure(key, signature, build, *, title=None, meta=None, export=True, caption=None):
    """
    Show a figure built by build() (a matplotlib Figure). The PNG is cached under
    `key` and only rebuilt when `signature` changes, so reruns are fast.
    title/meta: name and settings of the plot in "Save plots as PDF".
    """
    cache = st.session_state.setdefault("_fig_cache", {})
    entry = cache.get(key)
    if entry is None or entry[0] != signature:
        cache[key] = (signature, fig_to_png(build()))
    png = cache[key][1]
    st.image(png, caption=caption, width="stretch")
    if export:
        export_pdf.register(key, title or caption or key, [(None, png)], meta)
    return png


def clear_figures(prefixes=None):
    """Forget cached figures (all, or those whose key starts with a prefix)."""
    d = st.session_state.get("_fig_cache", {})
    for k in list(d):
        if prefixes is None or any(k.startswith(p) for p in prefixes):
            del d[k]


def _set_export_choice(value):
    st.session_state["export_choice"] = value


def export_section(common_meta, file_stem="latent_space_plots"):
    """Bottom of the page: pick plots and download them as a PDF with their settings."""
    ss = st.session_state
    section("Save plots as PDF", "export_pdf")
    available = export_pdf.items()
    if not available:
        st.info("The plots you make will be listed here, ready to be saved.")
        return
    options = list(available)
    ss["export_choice"] = [k for k in ss.get("export_choice") or [] if k in available]

    def label(k):
        n = len(available[k]["images"])
        return available[k]["title"] + (f" · {n} times" if n > 1 else "")

    c1, c2, _ = st.columns([1, 1, 5])
    c1.button("Select all", key="export_all", on_click=_set_export_choice, args=(options,), width="stretch")
    c2.button("Clear", key="export_none", on_click=_set_export_choice, args=([],), width="stretch")
    chosen = st.pills("Plots to include (click to select)", options, selection_mode="multi", format_func=label,
                      key="export_choice")
    chosen_items = [available[k] for k in chosen or []]
    pages = sum(len(item["images"]) for item in chosen_items)
    st.download_button(
        f"Download PDF ({pages} plot page{'s' if pages != 1 else ''})" if chosen_items else "Download PDF",
        data=lambda: export_pdf.build_pdf(chosen_items, common_meta),
        file_name=f"{file_stem}.pdf", mime="application/pdf", type="primary", disabled=not chosen_items,
        key="export_download", icon=":material/picture_as_pdf:",
    )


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
    d = container.date_input("Forecast time – date (UTC)", min_value=dates[0], max_value=dates[-1],
                             key=date_key, help=tip("date"))
    hours = sorted({t.hour for t in all_times if t.date() == d})
    if not hours:
        nearest = min(dates, key=lambda x: abs((x - d).days))
        container.warning(f"No data on {d}. Using the nearest date with data: {nearest}.")
        d = nearest
        hours = sorted({t.hour for t in all_times if t.date() == d})
    if ss.get(hour_key) not in hours:
        ss[hour_key] = hours[0]
    h = container.selectbox("Forecast time – hour (UTC)", hours, format_func=lambda x: f"{x:02d}:00",
                            key=hour_key, help=tip("hour"))
    t = pd.Timestamp(d.year, d.month, d.day, h, tz="UTC")
    container.caption(f"The model starts {FORECAST_STEP_HOURS} h earlier, at {init_time(t):%Y-%m-%d %H:%M} UTC "
                      "(initialisation), and forecasts this time.")
    return t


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


def _apply_map_click(key):
    """on_change of the folium map: move the point to the clicked position (before the widgets exist)."""
    ss = st.session_state
    click = (ss.get(f"{key}_map") or {}).get("last_clicked")
    if click:
        ss[f"{key}_lat"] = round(float(click["lat"]), 2)
        ss[f"{key}_lon"] = round(((float(click["lng"]) + 180) % 360) - 180, 2)


def map_picker(mesh_lat, mesh_lon, *, key="overlay", field=None, field_kind="field", field_label=None,
               show_radius=True, default=(0.0, 0.0, 2.0), height=430):
    """
    Folium map: click to set a point (and radius). Values live in
    st.session_state[f"{key}_lat"], [f"{key}_lon"], [f"{key}_radius"].
    field: optional dict with "data", "lat", "lon" drawn semi-transparently;
    field_label says what it shows (variable and time).
    Returns (lat, lon, radius_deg, region_nodes).
    """
    ss = st.session_state
    lat_key, lon_key, rad_key = f"{key}_lat", f"{key}_lon", f"{key}_radius"
    ss.setdefault(lat_key, default[0])
    ss.setdefault(lon_key, default[1])
    ss.setdefault(rad_key, default[2])

    col_map, col_ctrl = st.columns([3, 1.2])
    with col_ctrl:
        if show_radius:
            st.slider("Radius (degrees)", 0.5, 30.0, step=0.01, key=rad_key, help=tip("radius"))
            st.caption(f"≈ {ss[rad_key] * KM_PER_DEG:,.0f} km")
        show_field = field is not None and st.toggle("Show weather field on map", value=True,
                                                     key=f"{key}_show_field", help=tip("show_field"))
        if show_field and field_label:
            st.caption(f"Map colours: {field_label}")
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
        # Drawn as vector circles (no marker image that could fail to load and show "?")
        folium.CircleMarker([lat0, lon0], radius=7, color="white", weight=3, fill=True, fill_color="#1C241D",
                            fill_opacity=1, tooltip=f"{lat0:.2f}°, {lon0:.2f}°").add_to(fg)
        # A click is applied in the on_change callback, before the next run: no extra rerun,
        # so no other setting on the page is lost.
        st_folium(m, key=f"{key}_map", height=height, use_container_width=True, feature_group_to_add=fg,
                  returned_objects=["last_clicked"], wrap_longitude=True,
                  on_change=lambda: _apply_map_click(key))

    return lat0, lon0, radius, region


# =========================================================
# Time series: time selection and date viewer
# =========================================================

SERIES_INTERVALS = {6: "6 hours", 12: "12 hours", 24: "1 day", 48: "2 days", 168: "1 week"}
SERIES_MEMORY_LIMIT_GB = 6.0
SERIES_MAX_FRAMES = 120


def series_time_picker(all_times, bytes_per_time, key="series", container=None):
    """
    Start/end date and hour plus an interval; returns the list of selected times
    (only times with data), limited by SERIES_MAX_FRAMES and a memory budget.
    """
    container = container or st.sidebar
    ss = st.session_state
    dates = sorted({t.date() for t in all_times})
    for k, default in ((f"{key}_start", dates[0]), (f"{key}_end", dates[min(len(dates) - 1, 6)])):
        if ss.get(k) is None or not (dates[0] <= ss[k] <= dates[-1]):
            ss[k] = default
    def _keep_end_after_start():
        if ss[f"{key}_end"] < ss[f"{key}_start"]:
            ss[f"{key}_end"] = min(ss[f"{key}_start"] + pd.Timedelta(days=3), dates[-1])

    c1, c2 = container.columns(2)
    start_d = c1.date_input("Start date", min_value=dates[0], max_value=dates[-1], key=f"{key}_start",
                            on_change=_keep_end_after_start)
    end_d = c2.date_input("End date", min_value=dates[0], max_value=dates[-1], key=f"{key}_end")
    hours = sorted({t.hour for t in all_times})
    if ss.get(f"{key}_hour") not in hours:
        ss[f"{key}_hour"] = 12 if 12 in hours else hours[0]
    start_h = c1.selectbox("Start hour (UTC)", hours, format_func=lambda h: f"{h:02d}:00", key=f"{key}_hour")
    ss.setdefault(f"{key}_interval", 12)
    interval = c2.selectbox("Every", list(SERIES_INTERVALS), format_func=SERIES_INTERVALS.get,
                            key=f"{key}_interval", help="How often to take a time between start and end.")

    start = pd.Timestamp(start_d.year, start_d.month, start_d.day, start_h, tz="UTC")
    end = pd.Timestamp(end_d.year, end_d.month, end_d.day, 23, 59, tz="UTC")
    available = set(all_times)
    wanted = pd.date_range(start, end, freq=f"{interval}h")
    times = [t for t in wanted if t in available]

    max_by_memory = max(1, int(SERIES_MEMORY_LIMIT_GB * 1e9 // bytes_per_time))
    limit = min(SERIES_MAX_FRAMES, max_by_memory)
    if len(times) > limit:
        container.warning(f"{len(times)} times selected – only the first {limit} are used "
                          f"(limit {SERIES_MAX_FRAMES} times / {SERIES_MEMORY_LIMIT_GB:g} GB).")
        times = times[:limit]
    if not times:
        container.error("No times with data in this range – change the dates.")
    else:
        missing = len(wanted) - len([t for t in wanted if t in available])
        gb = len(times) * bytes_per_time / 1e9
        container.caption(f"**{len(times)} forecast times** selected ({times[0]:%Y-%m-%d %H} → {times[-1]:%Y-%m-%d %H} UTC; "
                          f"each forecast starts {FORECAST_STEP_HOURS} h earlier)"
                          f" · ≈ {gb:.1f} GB in memory" + (f" · {missing} times without data skipped" if missing else ""))
    return times


def series_vlim(stack, centred):
    """Colour limits shared by all frames: |max| for centred quantities, (min, max) otherwise."""
    if centred:
        return float(np.nanmax(np.abs(stack)))
    return float(np.nanmin(stack)), float(np.nanmax(stack))


# =========================================================
# Paper presets and shareable links (URL query parameters)
# =========================================================

def _set_choice(key, value):
    st.session_state[key] = st.session_state[f"_{key}_last"] = value


def apply_paper_case(case, settings):
    """Set all widgets for a paper case (call before the widgets are created) and load it."""
    ss = st.session_state
    t = pd.Timestamp(case["time"])
    _set_choice("mode", "guided")
    _set_choice("time_mode", "single")
    ss.update({
        "selected_model": settings["model"], "flt_date": t.date(), "flt_hour": t.hour,
        "overlay_lat": case["lat"], "overlay_lon": case["lon"], "overlay_radius": case["radius"],
        "N_top": settings["n_top"], "selected_proc_step": settings["proc_step"], "n_pcs": settings["n_pcs"],
        "use_translator_widget": settings["translator"], "selected_var": case["var"][0],
        "selected_level_value": case["var"][1], "cosine_reference": "first",
        "_auto_load": True, "_preset_info": case["label"],
    })


URL_KEYS = {
    # url parameter: (session key, parser)
    "mode": ("mode", str), "time": ("time_mode", str), "style": ("plot_style", str),
    "model": ("selected_model", str),
    "date": ("flt_date", lambda v: pd.Timestamp(v).date()), "hour": ("flt_hour", int),
    "start": ("series_start", lambda v: pd.Timestamp(v).date()), "end": ("series_end", lambda v: pd.Timestamp(v).date()),
    "shour": ("series_hour", int), "every": ("series_interval", int), "step": ("series_step", int),
    "lat": ("overlay_lat", float), "lon": ("overlay_lon", float), "r": ("overlay_radius", float),
}
CHOICE_KEYS = {"mode", "time_mode", "plot_style"}


def apply_url_settings(models):
    """On the first run of a session, take settings from the URL (a shared link) and load the data."""
    ss = st.session_state
    if ss.get("_url_applied"):
        return
    ss["_url_applied"] = True
    params = st.query_params.to_dict()
    if not params:
        return
    for name, (key, parse) in URL_KEYS.items():
        if name in params:
            try:
                value = parse(params[name])
            except (ValueError, TypeError):
                continue
            if key in CHOICE_KEYS:
                _set_choice(key, value)
            else:
                ss[key] = value
    for name, key in (("lat", "exp_point_lat"), ("lon", "exp_point_lon"), ("r", "exp_point_radius")):
        if name in params:  # the explorer's clicked point uses its own keys
            try:
                ss[key] = float(params[name])
            except ValueError:
                pass
    if ss.get("selected_model") not in models:
        ss.pop("selected_model", None)
    elif "date" in params or "start" in params:
        ss["_auto_load"] = True


def write_url_settings(mode, time_mode, style, model_key):
    """Keep the web address shown by the browser in sync with the current view; returns the settings."""
    ss = st.session_state
    params = {"mode": mode, "time": time_mode, "style": style, "model": model_key}
    if time_mode == "single" and ss.get("flt_date") is not None:
        params.update(date=str(ss["flt_date"]), hour=str(ss.get("flt_hour", 0)))
    elif time_mode == "series" and ss.get("series_start") is not None:
        params.update(start=str(ss["series_start"]), end=str(ss["series_end"]), shour=str(ss.get("series_hour")),
                      every=str(ss.get("series_interval")), step=str(ss.get("series_step")))
    prefix = "exp_point" if mode == "explorer" else "overlay"
    if f"{prefix}_lat" in ss:
        params.update(lat=f"{ss[prefix + '_lat']:g}", lon=f"{ss[prefix + '_lon']:g}", r=f"{ss[prefix + '_radius']:g}")
    if st.query_params.to_dict() != params:
        st.query_params.from_dict(params)
    return params


def share_link(params):
    """Full link that opens the app with these settings (the same as the browser's web address)."""
    base = (st.context.url or "").split("?")[0]
    return f"{base}?{urlencode(params)}"
