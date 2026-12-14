# export_pdf.py
#
# "Save plots as PDF": every plot shown on the page registers itself here with
# its title, its image(s) and the settings used to make it. At the bottom of the
# page the user picks plots; the PDF gets one page per plot (one per time for a
# date viewer) with those settings printed next to it. This is a record of an
# analysis, not a publication figure (that is the "Paper figure" section).

import base64
import io
import textwrap
from datetime import datetime, timezone

import numpy as np
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PIL import Image

PAGE_SIZE = (11.69, 8.27)  # A4 landscape, inches
_ITEMS = "_export_items"


def start_run():
    """Forget the plots of the previous run (call once, at the top of the app)."""
    st.session_state[_ITEMS] = {}


def register(key, title, images, meta=None):
    """
    Offer a plot for the PDF.

    images: list of (label, image); image is PNG/WebP bytes or a data URI, label is
            None for a single figure or e.g. the time for frames of a date viewer.
    meta:   settings specific to this plot, e.g. {"Channel": 464, "Processor step": 16}
    """
    st.session_state.setdefault(_ITEMS, {})[key] = {"title": title, "images": list(images), "meta": dict(meta or {})}


def items():
    """Plots registered in this run, in the order they appear on the page."""
    return st.session_state.get(_ITEMS, {})


def _array(image):
    if isinstance(image, str):  # data URI
        image = base64.b64decode(image.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))


def _lines(meta, width=48):
    out = []
    for k, v in meta.items():
        if v is None or v == "":
            continue
        out.extend(textwrap.wrap(f"{k}: {v}", width, subsequent_indent="    ") or [""])
    return out


def _page(title, subtitle=None):
    fig = Figure(figsize=PAGE_SIZE)
    fig.text(0.04, 0.95, title, fontsize=15, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.04, 0.905, subtitle, fontsize=11, va="top", color="#444444")
    return fig


def build_pdf(chosen, common_meta):
    """
    PDF bytes for the chosen plots (list of registered items). Uses matplotlib's
    object API only, so it can run on the download button's background thread.
    """
    buf = io.BytesIO()
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with PdfPages(buf) as pdf:
        # cover page: common settings and the list of plots
        fig = _page("AI weather model latent space visualiser – saved plots", f"Created {created}")
        fig.text(0.04, 0.84, "\n".join(_lines(common_meta, 70)), fontsize=11, va="top", linespacing=1.6)
        contents = [f"{i + 1}. {item['title']}" + (f"  ({len(item['images'])} pages, one per time)"
                                                    if len(item["images"]) > 1 else "")
                    for i, item in enumerate(chosen)]
        fig.text(0.52, 0.84, "Plots in this file:\n" + "\n".join(contents[:40]), fontsize=10, va="top",
                 linespacing=1.5)
        pdf.savefig(fig)

        for item in chosen:
            meta_lines = _lines(item["meta"]) + [""] + _lines(common_meta)
            for label, image in item["images"]:
                fig = _page(item["title"], label)
                ax = fig.add_axes([0.04, 0.05, 0.64, 0.82])
                ax.imshow(_array(image))
                ax.set_axis_off()
                fig.text(0.70, 0.87, "Settings used", fontsize=11, fontweight="bold", va="top")
                fig.text(0.70, 0.83, "\n".join(meta_lines), fontsize=9, va="top", linespacing=1.5,
                         family="monospace")
                pdf.savefig(fig)
    return buf.getvalue()
