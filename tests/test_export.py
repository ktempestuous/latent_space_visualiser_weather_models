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


def test_pdf_pages_are_vector_graphics():
    from plotting import plot_lines
    lat = np.linspace(-80, 80, 300)
    lon = np.linspace(-170, 170, 300)
    chosen = [
        {"title": "Channel 464 at the clicked point", "meta": {"Channel": 464, "Processor step (P)": 16},
         "pages": [(None, lambda: plot_lines([0, 1, 2], {"a": [1, 3, 2]}))]},
        {"title": "Latent channel 360 over time", "meta": {"Channel": 360},
         "pages": [(f"Forecast time 2016-03-0{d} 18 UTC",
                    lambda d=d: plot_map(np.sin(np.radians(lat * d)), lat, lon, kind="channel", style="paper"))
                   for d in (8, 9)]},
    ]
    done = []
    pdf = build_pdf(chosen, {"Model": "GraphCast small", "Translator": "on"}, progress=lambda d, n: done.append(d))
    assert pdf.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 1 + 1 + 2
    assert done == [1, 2, 3]
    assert b"/Subtype /Image" not in pdf  # mesh maps, colour bars and lines are all vector graphics


def test_pdf_grid_field_at_native_resolution():
    lat, lon = np.linspace(90, -90, 91), np.linspace(-180, 178, 180)
    field = np.cos(np.radians(lat))[:, None] * np.ones(180)
    pdf = build_pdf([{"title": "ERA5", "meta": {}, "pages": [(None, lambda: plot_map(field, lat, lon, kind="field"))]}],
                    {"Model": "test"})
    sizes = [(int(w), int(h)) for w, h in re.findall(rb"/Subtype /Image /Width (\d+) /Height (\d+)", pdf)]
    assert sizes == [(180, 91)]  # one pixel per grid cell; the colour bar is vector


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
