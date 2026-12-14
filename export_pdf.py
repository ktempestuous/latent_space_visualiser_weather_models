# export_pdf.py
#
# "Save plots as PDF": every plot shown on the page registers itself here with
# its title, the function(s) that draw it and the settings used to make it. At
# the bottom of the page the user picks plots; each is drawn again and saved as
# vector graphics on its own PDF page (gridded ERA5 fields as native-resolution
# images), with its title above and its settings
# below. This is a record of an analysis, not a publication figure (that is the
# "Paper figure" section).

import io
import textwrap
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

COVER_SIZE = (11.69, 8.27)  # A4 landscape, inches
_ITEMS = "_export_items"


def start_run():
    """Forget the plots of the previous run (call once, at the top of the app)."""
    st.session_state[_ITEMS] = {}


def register(key, title, pages, meta=None, signature=None):
    """
    Offer a plot for the PDF.

    pages:     list of (label, draw); draw() returns a matplotlib Figure. label is None for a
               single figure, or e.g. the time for the frames of a date viewer (one page each).
    meta:      settings specific to this plot, e.g. {"Channel": 464, "Processor step (P)": 16}
    signature: identifies the content (a created PDF is outdated when it changes)
    """
    st.session_state.setdefault(_ITEMS, {})[key] = {"title": title, "pages": list(pages), "meta": dict(meta or {}),
                                                     "signature": repr(signature)}


def items():
    """Plots registered in this run, in the order they appear on the page."""
    return st.session_state.get(_ITEMS, {})


def _lines(meta, width):
    out = []
    for k, v in meta.items():
        if v is None or v == "":
            continue
        out.extend(textwrap.wrap(f"{k}: {v}", width, subsequent_indent="    ") or [""])
    return out


def _cover(chosen, common_meta):
    fig = plt.figure(figsize=COVER_SIZE)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.text(0.04, 0.95, "AI weather model latent space visualiser – saved plots", fontsize=15,
             fontweight="bold", va="top")
    fig.text(0.04, 0.905, f"Created {created}", fontsize=11, va="top", color="#444444")
    fig.text(0.04, 0.84, "\n".join(_lines(common_meta, 70)), fontsize=11, va="top", linespacing=1.6)
    contents = [f"{i + 1}. {item['title']}" + (f"  ({len(item['pages'])} pages, one per time)"
                                                if len(item["pages"]) > 1 else "")
                for i, item in enumerate(chosen)]
    fig.text(0.52, 0.84, "Plots in this file:\n" + "\n".join(contents[:40]), fontsize=10, va="top", linespacing=1.5)
    return fig


def _vectorise(fig):
    """
    Colour bars as vector graphics (matplotlib rasterises long gradients by default), and gridded fields
    embedded at their native resolution: one image pixel per grid cell, no resampling or smoothing.
    """
    for ax in fig.axes:
        for image in ax.images:
            image.set_interpolation("none")
        for collection in ax.collections:
            collection.set_rasterized(False)


def _annotate(fig, title, label, meta_lines):
    """Title (and time) just above the drawn plot, settings just below it; the page is cropped to fit them."""
    width, height = fig.get_size_inches()
    drawn = fig.get_tightbbox(fig.canvas.get_renderer())  # in inches
    x0, top, bottom = drawn.x0 / width, drawn.y1 / height, drawn.y0 / height
    fig.text(x0, top + 0.45 / height, title, fontsize=13, fontweight="bold", va="bottom", ha="left")
    if label:
        fig.text(x0, top + 0.15 / height, label, fontsize=10, va="bottom", ha="left", color="#444444")
    fig.text(x0, bottom - 0.25 / height, "Settings used\n" + "\n".join(meta_lines), fontsize=8, va="top",
             ha="left", family="monospace", linespacing=1.4)


def build_pdf(chosen, common_meta, progress=None):
    """
    PDF bytes for the chosen plots (registered items): a cover page, then one page per plot
    (one per time for a date viewer), drawn again as vector graphics.
    Must run in the app's script thread (the drawing functions use pyplot).
    """
    total = sum(len(item["pages"]) for item in chosen)
    done = 0
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        cover = _cover(chosen, common_meta)
        pdf.savefig(cover)
        plt.close(cover)
        for item in chosen:
            for label, draw in item["pages"]:
                fig = draw()
                _vectorise(fig)
                width_chars = max(60, int(fig.get_size_inches()[0] * 14))
                meta_lines = _lines(item["meta"], width_chars) + [""] + _lines(common_meta, width_chars)
                _annotate(fig, item["title"], label, meta_lines)
                pdf.savefig(fig, bbox_inches="tight", pad_inches=0.3)
                plt.close(fig)
                done += 1
                if progress:
                    progress(done, total)
    return buf.getvalue()
