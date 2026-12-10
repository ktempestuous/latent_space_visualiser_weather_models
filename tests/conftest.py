# Shared fixtures: small synthetic datasets in a temporary folder, so the tests
# run without the real model output.
import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N_NODES, LATENT_DIM, N_STEPS = 30, 8, 3


def _model_cfg(tmp_path, structure, era5_template):
    return {
        "key": f"test_{structure}",
        "label": "Test model",
        "latent": {"dir": str(tmp_path / "latents"), "translator_dir": str(tmp_path / "translators"),
                   "structure": structure, "use_translator_default": True, "processor_step_max": N_STEPS - 1},
        "era5": {"basepath": str(tmp_path / "era5"), "file_template": era5_template},
        "graph_coords_filepath": str(tmp_path / "mesh.npy"),
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    }


def _write_common(tmp_path, rng):
    (tmp_path / "latents").mkdir()
    (tmp_path / "translators").mkdir()
    (tmp_path / "era5").mkdir()
    for step in range(N_STEPS - 1):
        np.savez(tmp_path / "translators" / f"translator_matrix_{step}_gnn.npz",
                 W=rng.normal(size=(LATENT_DIM, LATENT_DIM)).astype(np.float32),
                 b=rng.normal(size=LATENT_DIM).astype(np.float32))
    xyz = rng.normal(size=(N_NODES, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    cos_phi = xyz[:, 0] / np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
    sin_phi = xyz[:, 1] / np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
    np.save(tmp_path / "mesh.npy", np.stack([xyz[:, 2], cos_phi, sin_phi], axis=1))


def era5_dataset(times, rng, nlat=19, nlon=36):
    lat = np.linspace(90, -90, nlat)
    lon = np.arange(nlon) * (360 / nlon)
    plev = np.array([1000.0, 500.0])
    return xr.Dataset(
        {"geopot": (("time", "plev", "lat", "lon"), rng.normal(size=(len(times), 2, nlat, nlon)).astype(np.float32),
                    {"units": "m2 s-2"}),
         "t_2m": (("time", "lat", "lon"), rng.normal(size=(len(times), nlat, nlon)).astype(np.float32), {"units": "K"})},
        coords={"time": pd.DatetimeIndex(times), "plev": plev, "lat": lat, "lon": lon},
    )


@pytest.fixture
def structure1_model(tmp_path):
    """Monthly files (structure 1) + monthly ERA5 files."""
    tmp_path = tmp_path / "structure1"
    tmp_path.mkdir()
    rng = np.random.default_rng(1)
    _write_common(tmp_path, rng)
    arrays = {}
    for step in range(N_STEPS):
        arr = rng.normal(size=(6, N_NODES, 1, LATENT_DIM)).astype(np.float32)
        arrays[step] = arr
        np.savez(tmp_path / "latents" / f"latent_mesh_step_{step:02d}_2016_01.npz", latent=arr)
    times = pd.date_range("2016-01-01 00:00", "2016-01-03 00:00", freq="6h")
    era5_dataset(times, rng).to_netcdf(tmp_path / "era5" / "era5_201601.nc")
    cfg = _model_cfg(tmp_path, "graphcast_structure_1", "era5_{t:%Y%m}.nc")
    return cfg, arrays


@pytest.fixture
def structure2_model(tmp_path):
    """One file per time (structure 2) + one ERA5 file per time in yearly folders."""
    tmp_path = tmp_path / "structure2"
    tmp_path.mkdir()
    rng = np.random.default_rng(2)
    _write_common(tmp_path, rng)
    times = pd.date_range("2020-01-01 12:00", periods=4, freq="6h")
    arrays = {}
    for t in times:
        steps = {f"step_{s}": rng.normal(size=(N_NODES, 1, LATENT_DIM)).astype(np.float32) for s in range(N_STEPS)}
        arrays[t.tz_localize("UTC")] = steps
        np.savez_compressed(tmp_path / "latents" / f"all_latents_{t:%Y-%m-%d-%H-%M}.npz", **steps)
    (tmp_path / "era5" / "2020").mkdir()
    for t in pd.date_range("2020-01-01 06:00", periods=5, freq="6h"):
        era5_dataset([t], rng).to_netcdf(tmp_path / "era5" / "2020" / f"era_{t:%Y-%m-%dT%H}Z.nc")
    cfg = _model_cfg(tmp_path, "graphcast_structure_2", "{t:%Y}/era_{t:%Y-%m-%dT%H}Z.nc")
    return cfg, arrays
