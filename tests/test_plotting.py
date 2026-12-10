import numpy as np
import pytest

import plotting as pl

PNG = b"\x89PNG"


@pytest.mark.parametrize("style", pl.PLOT_STYLES)
def test_maps_render(style):
    rng = np.random.default_rng(0)
    lat = np.linspace(90, -90, 19); lon = np.arange(0, 360, 10.0)
    field = rng.normal(size=(19, 36))
    for kind in ("field", "residual"):
        assert pl.fig_to_png(pl.plot_map(field, lat, lon, kind=kind, style=style, title="t")).startswith(PNG)
    node_lat = rng.uniform(-90, 90, 200); node_lon = rng.uniform(-180, 180, 200)
    for kind in ("channel", "cosine", "pca"):
        fig = pl.plot_map(rng.normal(size=200), node_lat, node_lon, kind=kind, style=style,
                          circle=([0, 10, 0], [0, 0, 10]), region_nodes=np.arange(5), track=([0, 5], [0, 5]))
        assert pl.fig_to_png(fig).startswith(PNG)
    labels = rng.integers(-1, 4, 200)
    assert pl.fig_to_png(pl.plot_map(labels, node_lat, node_lon, kind="cluster", style=style)).startswith(PNG)


def test_other_plots():
    rng = np.random.default_rng(0)
    assert pl.fig_to_png(pl.plot_lines([0, 1, 2], {"a": [1, 2, 3]})).startswith(PNG)
    assert pl.fig_to_png(pl.plot_histograms({"a": rng.normal(size=50)})).startswith(PNG)
    assert pl.fig_to_png(pl.plot_heatmap(np.arange(6).reshape(2, 3), ["a", "b"], ["x", "y", "z"])).startswith(PNG)
    assert pl.fig_to_png(pl.plot_channel_scores(rng.random(20), [3])).startswith(PNG)
    Y = rng.normal(size=(50, 2)); labels = rng.integers(0, 3, 50)
    assert pl.fig_to_png(pl.plot_embedding_grid({"A": (Y, ""), "B": (Y, "")}, labels)).startswith(PNG)
