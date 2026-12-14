import numpy as np
import pytest

import analysis as an


def test_geodesic_circle_matches_node_selection():
    lats, lons = an.geodesic_circle(60.0, 170.0, 15.0)
    dist = an.great_circle_km(lats, lons, 60.0, 170.0)
    np.testing.assert_allclose(dist, 15.0 * an.KM_PER_DEG, rtol=1e-6)
    assert np.all((lons >= -180) & (lons <= 180))


def test_nodes_and_top_channels():
    lat = np.array([0.0, 1.0, 10.0]); lon = np.zeros(3)
    assert an.nodes_within_radius(lat, lon, 0.0, 0.0, 2.0).tolist() == [0, 1]
    latent = np.zeros((2, 6)); latent[1, 4] = -9; latent[0, 2] = 5
    assert an.top_channels(latent, 2).tolist() == [4, 2]


def test_cosine_and_reference():
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(10, 5))
    ref = an.reference_vector(latents, np.array([3, 4]), "first")
    sims = an.cosine_similarity_map(latents, ref)
    assert sims[3] == pytest.approx(1.0) and np.all(np.abs(sims) <= 1 + 1e-9)
    np.testing.assert_allclose(an.reference_vector(latents, np.array([3, 4]), "mean"), latents[[3, 4]].mean(0))


def test_pca_limits():
    X = np.random.default_rng(0).normal(size=(5, 10))
    with pytest.raises(ValueError):
        an.fit_pca(X, 8)
    pca, scores, explained = an.fit_pca(X, 3)
    assert scores.shape == (5, 3) and len(explained) == 3


def test_pca_is_reproducible():
    # 300 nodes x 512 channels with 8 PCs: scikit-learn picks its randomised solver here
    X = np.random.default_rng(0).normal(size=(300, 512)).astype(np.float32)
    first, scores_1, _ = an.fit_pca(X, 8)
    second, scores_2, _ = an.fit_pca(X, 8)
    assert first._fit_svd_solver == "randomized"
    np.testing.assert_array_equal(first.components_, second.components_)
    np.testing.assert_array_equal(scores_1, scores_2)


def test_time_series_analyses():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(30, 4))
    np.testing.assert_allclose(an.pearson_over_time(a, 3 * a + 1), 1.0)


def test_feature_tracking_follows_moving_feature():
    lat = np.linspace(0, 40, 41); lon = np.zeros(41); ref = np.ones(8)
    L = 0.01 * np.random.default_rng(0).normal(size=(5, 41, 8))
    for t in range(5):
        L[t, 10 + 3 * t] = ref
    result = an.track_feature(L, lat, lon, 10, ref, 5.0)
    assert result["nodes"].tolist() == [10, 13, 16, 19, 22]


def test_eof_pca_shapes():
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(4, 20, 6)).astype(np.float32)
    pca, scores, explained = an.eof_pca(latents.reshape(-1, 6), 3, latents)
    assert scores.shape == (4, 20, 3)
