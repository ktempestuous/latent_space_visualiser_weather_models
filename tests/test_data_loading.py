import numpy as np
import pandas as pd

import data_loading as dl
import graphcast_structure_1


def test_structure1_times_and_memmap(structure1_model):
    cfg, arrays = structure1_model
    times = dl.available_times(cfg)
    assert len(times) == 6
    assert times[0] == pd.Timestamp("2016-01-01 12:00", tz="UTC")
    # uncompressed members are memory-mapped
    path = f"{cfg['latent']['dir']}/latent_mesh_step_01_2016_01.npz"
    assert isinstance(graphcast_structure_1._open_array(path), np.memmap)
    latent, steps = dl.load_latents(cfg, times[2])
    assert steps == [0, 1, 2]
    for s in steps:
        np.testing.assert_array_equal(latent[s], arrays[s][2, :, 0, :])


def test_structure2_and_node_subset(structure2_model):
    cfg, arrays = structure2_model
    times = dl.available_times(cfg)
    assert len(times) == 4
    nodes = np.array([0, 5, 7])
    latent, _ = dl.load_latents(cfg, times[1], steps=[2], nodes=nodes)
    np.testing.assert_array_equal(latent[0], arrays[times[1]]["step_2"][nodes, 0, :])


def test_translator_skips_final_step(structure2_model):
    cfg, arrays = structure2_model
    t = dl.available_times(cfg)[0]
    raw = arrays[t]
    W, b = dl._translator(cfg["latent"]["translator_dir"], "translator_matrix_0_gnn.npz")
    np.testing.assert_allclose(dl.load_latent_step(cfg, t, 0, True), raw["step_0"][:, 0, :] @ W + b, rtol=1e-5)
    np.testing.assert_array_equal(dl.load_latent_step(cfg, t, 2, True), raw["step_2"][:, 0, :])


def test_series_matches_single_loads(structure1_model):
    cfg, _ = structure1_model
    times = dl.available_times(cfg)[:4]
    series = dl.load_latent_series(cfg, times, 1, use_translator=True)
    for i, t in enumerate(times):
        np.testing.assert_array_equal(series[i], dl.load_latent_step(cfg, t, 1, True))


def test_era5_monthly_and_per_timestep_templates(structure1_model, structure2_model):
    for cfg, t in ((structure1_model[0], pd.Timestamp("2016-01-02 06:00", tz="UTC")),
                   (structure2_model[0], pd.Timestamp("2020-01-01 18:00", tz="UTC"))):
        variables = dl.era5_variables(cfg, t)
        assert variables["t_2m"][0] is None and variables["geopot"][0] == "plev"
        pair = dl.load_era5_pair(cfg, t, "geopot", 500.0)
        np.testing.assert_allclose(pair["residual"], pair["flt"] - pair["fit"])
        series = dl.load_era5_series(cfg, [t - pd.Timedelta(hours=6), t], "geopot", 500.0)
        np.testing.assert_array_equal(series[0], pair["fit"])
        np.testing.assert_array_equal(series[1], pair["flt"])


def test_era5_to_mesh_index():
    lat = np.linspace(90, -90, 181)
    lon = np.arange(360.0)
    lat_idx, lon_idx = dl.era5_to_mesh_index(lat, lon, np.array([45.2, -10.0]), np.array([-100.4, 179.6]))
    assert lat[lat_idx].tolist() == [45.0, -10.0]
    assert lon[lon_idx].tolist() == [260.0, 180.0]
