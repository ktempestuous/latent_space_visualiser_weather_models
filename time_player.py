# time_player.py
#
# Date viewer for maps that change over time. All frames are drawn once on the
# server (with a progress bar) and sent to the browser in one go; the browser
# then plays them back itself. Playing and flicking between times therefore
# never waits for the server and runs smoothly from the first time.

import base64
import io

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

import export_pdf

FRAME_FORMAT = "webp"     # ~5x smaller than PNG at the same visual quality
FRAME_QUALITY = 85
FRAME_SETS_KEPT = 12      # map sets kept, so switching back (e.g. to a channel) is instant

_CSS = """
.ltp { font-family: var(--st-font, sans-serif); color: var(--st-text-color, inherit); outline: none; }
.ltp-bar { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 0.5rem; }
.ltp-btn, .ltp-speed {
  font: inherit; font-size: 0.95rem; color: inherit;
  background: var(--st-secondary-background-color, transparent);
  border: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.4));
  border-radius: var(--st-base-radius, 0.5rem); padding: 0.25rem 0.7rem; cursor: pointer;
}
.ltp-btn:hover:not(:disabled) { border-color: var(--st-primary-color, #5E7F65); }
.ltp-btn:disabled, .ltp-speed:disabled, .ltp-slider:disabled { opacity: 0.45; cursor: default; }
.ltp-play { min-width: 6.5rem; }
.ltp-speed option { background: var(--st-background-color, #fff); color: var(--st-text-color, #000); }
.ltp-slider { flex: 1 1 10rem; min-width: 8rem; accent-color: var(--st-primary-color, #5E7F65); }
.ltp-label { font-weight: 600; white-space: nowrap; font-variant-numeric: tabular-nums; }
.ltp-status { font-size: 0.85rem; opacity: 0.75; margin: 0 0 0.3rem 0; }
.ltp-grid { display: grid; gap: 0.75rem; }
.ltp-panel { margin: 0; min-width: 0; }
.ltp-title { font-size: 0.95rem; font-weight: 600; margin-bottom: 0.25rem; }
.ltp-panel img { width: 100%; height: auto; display: block; background: #fff; border-radius: 4px; }
.ltp-caption { font-size: 0.85rem; opacity: 0.75; margin-top: 0.35rem; }
.ltp-single { margin-top: 0.5rem; }
@media (max-width: 700px) { .ltp-grid { grid-template-columns: 1fr !important; } }
"""

_JS = r"""
// Playback state survives reruns of the app (keyed by the viewer's id).
const STATE = (window.__latentTimePlayer = window.__latentTimePlayer || {});

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector("div.ltp");
  if (!root) { root = el("div", "ltp"); parentElement.appendChild(root); }
  root.innerHTML = "";
  const n = data.labels.length;
  const s = STATE[data.id] || (STATE[data.id] = { idx: 0, speed: 800 });
  if (s.idx >= n) s.idx = 0;
  let timer = null;

  // ---- controls ----
  const bar = el("div", "ltp-bar");
  const prev = el("button", "ltp-btn", "◀"); prev.title = "Previous time (← key)";
  const play = el("button", "ltp-btn ltp-play", "▶ Play"); play.title = "Play / pause (space bar)";
  const next = el("button", "ltp-btn", "▶"); next.title = "Next time (→ key)";
  const slider = el("input", "ltp-slider");
  slider.type = "range"; slider.min = 0; slider.max = Math.max(n - 1, 0); slider.step = 1;
  slider.title = "Drag to jump to a time";
  const label = el("span", "ltp-label");
  const speed = el("select", "ltp-speed"); speed.title = "Playback speed";
  [["Slow", 1500], ["Normal", 800], ["Fast", 400]].forEach(([t, v]) => {
    const o = el("option", null, t); o.value = String(v); speed.appendChild(o);
  });
  speed.value = String(s.speed);
  bar.append(prev, play, next, slider, label, speed);
  root.appendChild(bar);
  const status = el("div", "ltp-status", "Loading the maps...");
  root.appendChild(status);

  // ---- maps (one or more panels sharing the slider) ----
  const grid = el("div", "ltp-grid");
  grid.style.gridTemplateColumns = `repeat(${data.panels.length}, minmax(0, 1fr))`;
  const imgs = data.panels.map((p) => {
    const fig = el("figure", "ltp-panel");
    if (p.title) fig.appendChild(el("figcaption", "ltp-title", p.title));
    const img = el("img"); img.alt = p.title || "map";
    fig.appendChild(img); grid.appendChild(fig);
    return img;
  });
  root.appendChild(grid);
  if (data.caption) root.appendChild(el("div", "ltp-caption", data.caption));
  let single = null;
  if (data.allowSingle) {
    single = el("button", "ltp-btn ltp-single", "Analyse this time on its own");
    single.title = "Open the time shown in single-time mode (loads it)";
    root.appendChild(single);
  }

  function show(i) {
    s.idx = ((i % n) + n) % n;
    imgs.forEach((img, k) => { img.src = data.panels[k].frames[s.idx]; });
    slider.value = String(s.idx);
    label.textContent = `${data.labels[s.idx]}  (${s.idx + 1}/${n})`;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = "▶ Play"; }
  function start() { stop(); timer = setInterval(() => show(s.idx + 1), s.speed); play.textContent = "⏸ Pause"; }

  prev.onclick = () => { stop(); show(s.idx - 1); };
  next.onclick = () => { stop(); show(s.idx + 1); };
  play.onclick = () => (timer ? stop() : start());
  slider.oninput = () => { stop(); show(parseInt(slider.value, 10)); };
  speed.onchange = () => { s.speed = parseInt(speed.value, 10); if (timer) start(); };
  if (single) single.onclick = () => { stop(); setTriggerValue("analyse", s.idx); };
  root.tabIndex = 0;
  root.onkeydown = (e) => {
    if (e.target === speed) return;
    if (e.key === "ArrowLeft") { prev.click(); e.preventDefault(); }
    else if (e.key === "ArrowRight") { next.click(); e.preventDefault(); }
    else if (e.key === " ") { play.click(); e.preventDefault(); }
  };

  show(s.idx);
  // Decode every frame before playback starts, so playing never waits for an image.
  const controls = [prev, play, next, slider, speed];
  controls.forEach((c) => { c.disabled = true; });
  const sources = data.panels.flatMap((p) => p.frames);
  const decoded = [];
  let done = 0;
  Promise.all(sources.map((src) => {
    const im = new Image(); im.src = src; decoded.push(im);
    return im.decode().catch(() => null).then(() => {
      done += 1; status.textContent = `Loading the maps... ${done}/${sources.length}`;
    });
  })).then(() => {
    status.remove();
    controls.forEach((c) => { c.disabled = n < 2; });
    root.__frames = decoded;  // keep the decoded images alive
  });
  return () => stop();
}
"""

_player = st.components.v2.component("latent_time_player", css=_CSS, js=_JS)


def time_label(t):
    return f"Forecast time {t:%Y-%m-%d %H} UTC"


def _encode(fig, bbox):
    buf = io.BytesIO()
    fig.savefig(buf, format=FRAME_FORMAT, bbox_inches=bbox, pil_kwargs={"quality": FRAME_QUALITY})
    plt.close(fig)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _render_frames(key, signature, n_times, panels):
    """
    Data URIs [panel][time], drawn once (with a progress bar) and cached.
    panels: list of (draw, shared): draw(i) -> Figure. A panel with a `shared` signature is cached
    under it, so the same maps in another viewer (e.g. a meteorological field) are not drawn again.
    """
    cache = st.session_state.setdefault("_frames", {})
    cache_keys = [repr(("shared", shared)) if shared is not None else repr((key, signature, k))
                  for k, (_, shared) in enumerate(panels)]
    missing = [k for k, ck in enumerate(cache_keys) if ck not in cache]
    total = n_times * len(missing)
    bar = st.progress(0.0, text="Drawing the maps for all times...") if total > 1 else None
    done = 0
    for k in missing:
        draw, row, bbox = panels[k][0], [], None
        for i in range(n_times):
            fig = draw(i)
            if bbox is None:  # same layout for every frame: measure it once, draw each frame once
                bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.2)
            row.append(_encode(fig, bbox))
            done += 1
            if bar:
                bar.progress(done / total, text=f"Drawing the maps for all times... {done}/{total}")
        cache[cache_keys[k]] = row
    if bar:
        bar.empty()
    uris = []
    for ck in cache_keys:
        cache[ck] = cache.pop(ck)  # most recently used last
        uris.append(cache[ck])
    while len(cache) > FRAME_SETS_KEPT:
        cache.pop(next(iter(cache)))
    return uris


def _decode(uri):
    return base64.b64decode(uri.split(",", 1)[1])


def make_gif(uris_per_panel, duration_ms=800):
    """Animated GIF of all times; several panels are placed side by side."""
    frames = []
    for i in range(len(uris_per_panel[0])):
        images = [Image.open(io.BytesIO(_decode(row[i]))).convert("RGB") for row in uris_per_panel]
        width, height = sum(im.width for im in images), max(im.height for im in images)
        canvas = Image.new("RGB", (width, height), "white")
        x = 0
        for im in images:
            canvas.paste(im, (x, 0))
            x += im.width
        frames.append(canvas.convert("P", palette=Image.ADAPTIVE))
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return buf.getvalue()


def _on_analyse(player_key, times):
    """'Analyse this time on its own' was pressed in the player: open that time in single-time mode."""
    value = (st.session_state.get(player_key) or {}).get("analyse")
    if value is not None and 0 <= int(value) < len(times):
        st.session_state["_pending_single_time"] = times[int(value)]


def time_viewer(key, times, frames, signature, *, panel_titles=None, caption=None, allow_single=True,
                export=None):
    """
    Date viewer for one or more maps that change over time (shared slider, play button).

    times:        list of Timestamps (forecast times)
    frames:       callable(i) -> matplotlib Figure for time index i, or a list of panels to show
                  several maps side by side. A panel is a callable, or (callable, shared_signature)
                  for maps that other viewers show as well (drawn only once).
    signature:    identifies the content; the maps are only re-drawn when it changes
    panel_titles: optional titles above the maps (one per panel)
    export:       optional list with (title, meta) or None per panel, offered in "Save plots as PDF"
                  (one PDF page per time, drawn as vector graphics)
    """
    panels = [f if isinstance(f, tuple) else (f, None)
              for f in (frames if isinstance(frames, list) else [frames])]
    titles = list(panel_titles or [None] * len(panels))
    uris = _render_frames(key, signature, len(times), panels)
    labels = [time_label(t) for t in times]
    player_key = f"{key}_player"
    try:
        _player(
            key=player_key,
            data={"id": key, "labels": labels, "caption": caption, "allowSingle": bool(allow_single),
                  "panels": [{"title": t, "frames": row} for t, row in zip(titles, uris)]},
            on_analyse_change=lambda: _on_analyse(player_key, times),
        )
    except TypeError:
        # Streamlit's AppTest cannot run custom components: show the first time instead
        for title, row in zip(titles, uris):
            st.image(_decode(row[0]), caption=f"{title or ''} {labels[0]}".strip())
    if len(times) > 1:
        st.download_button("Download as GIF", data=lambda: make_gif(uris), file_name=f"{key}.gif",
                           mime="image/gif", key=f"{key}_gif", icon=":material/download:",
                           help="An animation of all times (several maps side by side).")
    for k, entry in enumerate(export or []):
        if entry is None:
            continue
        title, meta = entry
        draw = panels[k][0]
        export_pdf.register(f"{key}_{k}", title, [(label, lambda i=i, draw=draw: draw(i))
                                                  for i, label in enumerate(labels)],
                            meta, (signature, panels[k][1], k))
