# data_loading.py
#
# All data access for the app:
#   - latent states (any registered structure, optional translator)
#   - ERA5 fields (one loader for all models, driven by a file template)
#   - mesh node coordinates
# Functions only read what is requested (single processor steps, single
# ERA5 variable/level) and cache results.

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st
import xarray as xr

from app_config import STRUCTURES

LEVEL_DIMS = ("plev", "level", "lev", "pressure_level")

# The netCDF/HDF5 libraries are not thread-safe, and Streamlit serves sessions in
# threads: every netCDF access goes through this lock.
NETCDF_LOCK = threading.RLock()


# =========================================================
# Latents
# =========================================================

def _structure(model_cfg):
    name = model_cfg["latent"]["structure"]
    if name not in STRUCTURES:
        raise ValueError(f"Unknown latent structure: {name}")
    return STRUCTURES[name]


@st.cache_data(show_spinner=False, ttl=3600)
def _time_index(model_cfg):
    return _structure(model_cfg).index_times(model_cfg)


def available_times(model_cfg):
    """Sorted list of forecast times (UTC pd.Timestamps) with latent data."""
    return sorted(_time_index(model_cfg))


def expected_latent_files(model_cfg):
    """Human-readable file pattern the model's latent_dir should contain."""
    return _structure(model_cfg).EXPECTED_FILES


@st.cache_data(show_spinner=False)
def available_steps(model_cfg):
    return _structure(model_cfg).available_steps(model_cfg)


@lru_cache(maxsize=64)
def _translator(translator_dir, filename):
    with np.load(os.path.join(translator_dir, filename)) as npz:
        return np.asarray(npz["W"], dtype=np.float32), np.asarray(npz["b"], dtype=np.float32)


def apply_translator(latent, model_cfg, step):
    """
    Map a latent state at processor step `step` into the final-step latent space.
    latent: (nodes, latent_dim). The final processor step has no translator.
    """
    if step >= model_cfg["latent"]["processor_step_max"]:
        return latent
    W, b = _translator(
        model_cfg["latent"]["translator_dir"],
        model_cfg["translator_template"].format(step=step),
    )
    return latent @ W + b


def _load_step_raw(model_cfg, index, time, step, use_translator, batch_num):
    """Load one step at one time given a precomputed time index (thread-safe, uncached)."""
    time = _as_utc(time)
    if time not in index:
        raise FileNotFoundError(f"No latent data for {time:%Y-%m-%d %H:%M} UTC")
    latent = _structure(model_cfg).load_step(model_cfg, index[time], step, batch_num)
    if use_translator:
        latent = apply_translator(latent, model_cfg, step)
    return latent.astype(np.float32, copy=False)


@st.cache_data(show_spinner=False, max_entries=64)
def load_latent_step(model_cfg, time, step, use_translator=False, batch_num=0):
    """Latent state of one processor step at one time: (nodes, latent_dim)."""
    return _load_step_raw(model_cfg, _time_index(model_cfg), time, step, use_translator, batch_num)


def load_latents(model_cfg, time, steps=None, nodes=None, use_translator=False, batch_num=0):
    """
    Latent states at one time.

    steps: list of processor steps (default: all available)
    nodes: optional array of node indices to keep
    Returns: (latent_out, steps) with latent_out of shape (n_steps, n_nodes, latent_dim)
    """
    if steps is None:
        steps = available_steps(model_cfg)
    arrays = []
    for step in steps:
        latent = load_latent_step(model_cfg, time, step, use_translator, batch_num)
        arrays.append(latent if nodes is None else latent[nodes])
    return np.stack(arrays, axis=0), list(steps)


def load_latent_series(model_cfg, times, step, use_translator=False, batch_num=0,
                       progress=None, max_workers=8):
    """
    One processor step at many times, loaded in parallel.

    progress: optional callable(n_done, n_total)
    Returns: (n_times, nodes, latent_dim)
    """
    times = list(times)
    index = _time_index(model_cfg)
    out = [None] * len(times)
    n_done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_load_step_raw, model_cfg, index, t, step, use_translator, batch_num): i
            for i, t in enumerate(times)
        }
        for future in futures:
            out[futures[future]] = future.result()
            n_done += 1
            if progress is not None:
                progress(n_done, len(times))
    return np.stack(out, axis=0)


# =========================================================
# Mesh nodes
# =========================================================

@st.cache_data(show_spinner=False)
def mesh_latlon(graph_coords_filepath):
    """
    Convert GraphCast mesh node features (cos θ, cos φ, sin φ) to latitude/longitude.
    Returns: (lat, lon) arrays in degrees, lon in [-180, 180].
    """
    mesh_nodes = np.load(graph_coords_filepath)
    theta = np.arccos(mesh_nodes[:, 0])                     # polar angle [0, π]
    phi = np.arctan2(mesh_nodes[:, 2], mesh_nodes[:, 1])    # azimuth [-π, π]
    return 90.0 - np.degrees(theta), np.degrees(phi)


# =========================================================
# ERA5
# =========================================================

def _as_utc(t):
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def era5_path(model_cfg, time):
    """Path of the ERA5 file holding `time` (template from paths.json)."""
    t = _as_utc(time).tz_localize(None)
    return os.path.join(model_cfg["era5"]["basepath"], model_cfg["era5"]["file_template"].format(t=t))


@st.cache_resource(show_spinner=False, max_entries=32)
def _open_era5(path):
    """Open an ERA5 file lazily (data is only read when selected)."""
    with NETCDF_LOCK:
        return xr.open_dataset(path)


def _select_time(ds, time, path):
    """
    Reduce a dataset to the requested time. Files with several times (e.g. monthly)
    must contain it; single-time files are used as they are.
    """
    if "time" not in ds.dims:
        return ds
    t = np.datetime64(_as_utc(time).tz_localize(None), "ns")
    file_times = ds["time"].values.astype("datetime64[ns]")
    match = np.where(file_times == t)[0]
    if len(match):
        return ds.isel(time=int(match[0]))
    if ds.sizes["time"] == 1:
        return ds.isel(time=0)
    raise ValueError(f"{path} has no data for {_as_utc(time):%Y-%m-%d %H} UTC")


def _check_exists(path, time):
    if not os.path.exists(path):
        raise FileNotFoundError(f"ERA5 file not found for {_as_utc(time):%Y-%m-%d %H} UTC: {path}")


def _era5_at(model_cfg, time):
    path = era5_path(model_cfg, time)
    _check_exists(path, time)
    return _select_time(_open_era5(path), time, path)


def level_dim(da):
    """Name of the vertical level dimension of a variable, or None."""
    return next((d for d in LEVEL_DIMS if d in da.dims), None)


def era5_variables(model_cfg, time):
    """
    Variables available at `time`.
    Returns: dict {var: (level_dim or None, levels array or None)}
    """
    with NETCDF_LOCK:
        ds = _era5_at(model_cfg, time)
        out = {}
        for var, da in ds.data_vars.items():
            if not {"lat", "lon"} <= set(da.dims):
                continue
            ldim = level_dim(da)
            out[var] = (ldim, None if ldim is None else ds[ldim].values)
        return out


@st.cache_data(show_spinner=False, max_entries=256)
def load_era5_field(model_cfg, time, var, level=None):
    """
    One ERA5 field at one time.
    Returns: dict with "data" (lat, lon), "lat", "lon", "units", "long_name"
    """
    with NETCDF_LOCK:
        ds = _era5_at(model_cfg, time)
        da = ds[var]
        ldim = level_dim(da)
        if ldim is not None:
            if level is None:
                raise ValueError(f"{var} has levels ({ldim}); please choose one")
            da = da.sel({ldim: level})
        return {
            "data": np.asarray(da.values, dtype=np.float32),
            "lat": ds["lat"].values,
            "lon": ds["lon"].values,
            "units": da.attrs.get("units", ""),
            "long_name": da.attrs.get("long_name", var),
        }


def load_era5_pair(model_cfg, flt_time, var, level=None, hours=6):
    """
    ERA5 at forecast initialisation (fit = flt - 6 h) and at the forecast time,
    plus the residual flt - fit.
    """
    flt_time = _as_utc(flt_time)
    fit = load_era5_field(model_cfg, flt_time - pd.Timedelta(hours=hours), var, level)
    flt = load_era5_field(model_cfg, flt_time, var, level)
    return {**fit, "fit": fit["data"], "flt": flt["data"], "residual": flt["data"] - fit["data"]}


def load_era5_series(model_cfg, times, var, level=None, progress=None):
    """
    One ERA5 field at many times: (n_times, lat, lon).
    Read one file after the other (netCDF/HDF5 is not thread-safe).
    """
    times = list(times)
    out = []
    for i, t in enumerate(times):
        out.append(_era5_field_uncached(model_cfg, t, var, level))
        if progress is not None:
            progress(i + 1, len(times))
    return np.stack(out, axis=0)


def _era5_field_uncached(model_cfg, time, var, level):
    """Uncached variant of load_era5_field returning only the data."""
    path = era5_path(model_cfg, time)
    _check_exists(path, time)
    with NETCDF_LOCK, xr.open_dataset(path) as ds:
        da = _select_time(ds, time, path)[var]
        ldim = level_dim(da)
        if ldim is not None:
            da = da.sel({ldim: level})
        return np.asarray(da.values, dtype=np.float32)


def era5_to_mesh_index(era5_lat, era5_lon, mesh_lat, mesh_lon):
    """
    Index of the nearest ERA5 grid point for every mesh node, assuming a regular
    lat/lon grid (as for ERA5). Returns (lat_idx, lon_idx) arrays of shape (nodes,).
    """
    era5_lat = np.asarray(era5_lat, dtype=float)
    era5_lon = np.asarray(era5_lon, dtype=float)
    dlat = era5_lat[1] - era5_lat[0]
    dlon = era5_lon[1] - era5_lon[0]
    lat_idx = np.clip(np.rint((mesh_lat - era5_lat[0]) / dlat), 0, len(era5_lat) - 1).astype(int)
    lon_idx = np.rint(((mesh_lon - era5_lon[0]) % 360) / dlon).astype(int) % len(era5_lon)
    return lat_idx, lon_idx
