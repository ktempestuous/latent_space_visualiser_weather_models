import io
import re

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from analysis import pc_summary, pca_loadings_table
from export_pdf import build_pdf
from plotting import fig_to_bytes, plot_map


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), color).save(buf, format="PNG")
    return buf.getvalue()


def _webp_uri(color):
    import base64
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), color).save(buf, format="WEBP")
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def test_pdf_has_cover_and_one_page_per_image():
    chosen = [
        {"title": "Latent channel 464 (P = 16)", "images": [(None, _png("red"))],
         "meta": {"Channel": 464, "Processor step (P)": 16}},
        {"title": "Channel over time", "images": [("Forecast time 2016-03-09 18 UTC", _webp_uri("blue")),
                                                  ("Forecast time 2016-03-10 06 UTC", _webp_uri("green"))],
         "meta": {"Channel": 360}},
    ]
    pdf = build_pdf(chosen, {"Model": "GraphCast small", "Translator": "on"})
    assert pdf.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 1 + 1 + 2


def test_gif_places_panels_side_by_side():
    from time_player import make_gif
    gif = make_gif([[_webp_uri("red"), _webp_uri("blue")], [_webp_uri("green"), _webp_uri("white")]])
    im = Image.open(io.BytesIO(gif))
    assert im.size == (240, 80) and im.n_frames == 2


def test_webp_frames_are_small():
    lat = np.linspace(-80, 80, 400)
    lon = np.linspace(-170, 170, 400)
    fig = plot_map(np.sin(np.radians(lat * 3)), lat, lon, kind="channel", style="paper")
    webp = fig_to_bytes(fig, "webp", quality=85)
    assert webp[:4] == b"RIFF" and len(webp) < 300_000


def test_loadings_table_and_summary():
    X = np.random.default_rng(0).normal(size=(200, 20))
    X[:, 7] *= 10  # channel 7 dominates PC0
    pca = PCA(3).fit(X)
    table = pca_loadings_table(pca)
    assert list(table.columns[:3]) == ["PC", "1st", "2nd"]
    assert table.loc[0, "1st"].startswith("7 (")
    summary = pc_summary(pca, 0)
    assert summary["Strongest channels (weight)"].startswith("7 (")
    assert summary["Explained variance"].endswith("%")
