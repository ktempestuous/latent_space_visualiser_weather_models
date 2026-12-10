# app_config.py

import os
import json
import pandas as pd
import xarray as xr
import streamlit as st
from pathlib import Path

from graphcast_structure_1 import (
    get_available_months_gc_1,
    get_available_times_gc_1,
    load_latent_gc_1,
)

from graphcast_structure_2 import (
    get_available_months_gc_2,
    get_available_times_gc_2,
    load_latent_gc_2,
)

# Local, machine-specific paths.json (gitignored) takes precedence;
# otherwise fall back to the demo-data config shipped with the repo.
_APP_DIR = Path(__file__).resolve().parent
LOCAL_CONFIG_PATH = _APP_DIR / "paths.json"
EXAMPLE_CONFIG_PATH = _APP_DIR / "paths.example.json"
CONFIG_PATH = LOCAL_CONFIG_PATH if LOCAL_CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH

def load_paths():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Missing paths.json and paths.example.json. "
            "Copy paths.example.json to paths.json and edit it."
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

PATHS = load_paths()

APP_DEFAULTS = {
    "latent_dim": 512,
    "batch_num": 0,
    "processor_step_max": 16,
    "figsize": (11, 7),
    "figsize_hist": (7, 5),
    "dpi": 100,
    "col_1_width": 3,
    "col_2_width": 2,
    "default_model": "graphcast_small",
    "default_latent_label": "flt",   # or "fit"
    "default_use_translator": True,
    "default_n_top": 9,
}

MODELS = {
    "graphcast_small": {
        "label": "GraphCast small",
        "latent": {
            "dir": PATHS["graphcast_small"]["latent_dir"],
            "translator_dir": PATHS["graphcast_small"]["translator_dir"],
            "structure": "graphcast_structure_1",
            "label": "flt",   # hardcoded here, not user-selected
            "use_translator_default": True,
            "processor_step_max": 16,
        },
        "era5": {
            "layout": "monthly",   # one file per month, see load_era5_monthly
            "filename": "Graphcast_small_processed_input_{ym_str}.nc",
            "basepath": PATHS["graphcast_small"]["era5_basepath"]},
        "graph_coords_filepath": PATHS["graphcast_small"]["graph_coords_filepath"],
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    },
}

# Optional models: only registered when their paths are configured in paths.json,
# so the demo config (paths.example.json, graphcast_small only) keeps working.

if "graphcast_small_2020" in PATHS:
    MODELS["graphcast_small_2020"] = {
        "label": "GraphCast small 2020",
        "latent": {
            "dir": PATHS["graphcast_small_2020"]["latent_dir"],
            "translator_dir": PATHS["graphcast_small_2020"]["translator_dir"],
            "structure": "graphcast_structure_2",
            "label": "flt",   # hardcoded here, not user-selected
            "use_translator_default": True,
            "processor_step_max": 16,
        },
        "era5": {
            "layout": "per_timestep",   # one file per time, see load_era5_per_timestep
            "basepath": PATHS["graphcast_small_2020"]["era5_basepath"]},
        "graph_coords_filepath": PATHS["graphcast_small_2020"]["graph_coords_filepath"],
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    }

if "graphcast_op" in PATHS:
    MODELS["graphcast_op"] = {
        "label": "GraphCast operational",
        "latent": {
            "dir": PATHS["graphcast_op"]["latent_dir"],
            "translator_dir": PATHS["graphcast_op"]["translator_dir"],
            "structure": "graphcast_structure_2",
            "label": "flt",   # hardcoded here, not user-selected
            "use_translator_default": True,
            "processor_step_max": 16,
        },
        "era5": {
            "layout": "per_timestep",
            "basepath": PATHS["graphcast_op"]["era5_basepath"]},
        "graph_coords_filepath": PATHS["graphcast_op"]["graph_coords_filepath"],
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    }

if "graphcast_std" in PATHS:
    MODELS["graphcast_std"] = {
        "label": "GraphCast standard",
        "latent": {
            "dir": PATHS["graphcast_std"]["latent_dir"],
            "translator_dir": PATHS["graphcast_std"]["translator_dir"],
            "structure": "graphcast_structure_2",
            "label": "flt",   # hardcoded here, not user-selected
            "use_translator_default": True,
            "processor_step_max": 16,
        },
        "era5": {
            "layout": "per_timestep",
            "basepath": PATHS["graphcast_std"]["era5_basepath"]},
        "graph_coords_filepath": PATHS["graphcast_std"]["graph_coords_filepath"],
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    }

# match models with functions to use for loading data

def get_available_months(model_cfg):
    structure = model_cfg["latent"]["structure"]

    if structure == "graphcast_structure_1":
        return get_available_months_gc_1(model_cfg)
    elif structure == "graphcast_structure_2":
        return get_available_months_gc_2(model_cfg)
#    elif structure == "other_structure_a":
#        return get_available_months_other_a(model_cfg)
    else:
        raise ValueError(f"Unknown latent structure: {structure}")

def get_available_times(year, month, model_cfg):
    structure = model_cfg["latent"]["structure"]

    if structure == "graphcast_structure_1":
        return get_available_times_gc_1(year, month, model_cfg)
    elif structure == "graphcast_structure_2":
        return get_available_times_gc_2(year, month, model_cfg)
    # elif structure == "other_structure_a":
    #     return get_available_times_other_a(year, month, model_cfg)
    else:
        raise ValueError(f"Unknown latent structure: {structure}")

@st.cache_data(show_spinner=False)
def load_latent(flt_time, model_cfg, batch_num, use_translator=False):
    structure = model_cfg["latent"]["structure"]
    if structure == "graphcast_structure_1":
        return load_latent_gc_1(flt_time, model_cfg, batch_num, use_translator)
    elif structure == "graphcast_structure_2":
        return load_latent_gc_2(flt_time, model_cfg, batch_num, use_translator)
    # elif structure == "other_structure_a":
    #     return load_latent_other_a(year, month, day, hour, model_cfg, use_translator)
    else:
        raise ValueError(f"Unknown latent structure: {structure}")


@st.cache_data(show_spinner=False)
def load_era5_fit_and_flt(flt_time, model_cfg):
    """
    Return ERA5 at fit (flt - 6h) and flt, dispatching on the model's ERA5 file layout.

    Returns:
        ds_pair with 2 times: [fit, flt]
    """
    layout = model_cfg["era5"].get("layout", "monthly")
    if layout == "monthly":
        return load_era5_monthly(flt_time, model_cfg)
    elif layout == "per_timestep":
        return load_era5_per_timestep(flt_time, model_cfg)
    else:
        raise ValueError(f"Unknown ERA5 layout: {layout}")


def load_era5_monthly(flt_time, model_cfg):
    """
    Load ERA5 for a month and return fit and flt slices using actual timestamps.

    flt_time: pandas.Timestamp, UTC
    Returns:
        ds_pair with 2 times: [fit, flt]
    """
    flt_time = pd.Timestamp(flt_time)
    if flt_time.tz is not None:
        flt_time = flt_time.tz_convert("UTC").tz_localize(None)

    fit_time = flt_time - pd.Timedelta(hours=6)

    ym_str = f"{fit_time.year}{fit_time.month:02d}"
    era5_filename = model_cfg["era5"]["filename"].format(ym_str=ym_str)
    era5_basepath = model_cfg["era5"]["basepath"]
    era5_filepath = os.path.join(era5_basepath, era5_filename)

    ds = xr.open_dataset(era5_filepath)

    # Make sure ERA5 time is comparable
    ds = ds.assign_coords(time=pd.to_datetime(ds.time.values))

    ds_pair = ds.sel(time=[fit_time, flt_time])

    if ds_pair.sizes["time"] != 2:
        raise ValueError(f"Could not find both fit={fit_time} and flt={flt_time} in ERA5 file.")

    return ds_pair


def load_era5_per_timestep(flt_time, model_cfg):
    """
    Load ERA5 fit and forecast files from a year-based directory hierarchy.

    Expected file layout:
        <basepath>/<YYYY>/era4aim_<YYYY>-<MM>-<DD>T<HH>Z.nc

    Example:
        /scratch/t/Tobias.Selz/aim-forecasts/init_era/2016/era4aim_2016-03-26T18Z.nc

    Parameters
    ----------
    flt_time : pandas.Timestamp or datetime-like
        Forecast valid time in UTC.

    Returns
    -------
    xarray.Dataset
        Dataset concatenated along time dimension with 2 entries:
        [fit_time, flt_time]
    """
    flt_time = pd.Timestamp(flt_time)
    if flt_time.tz is not None: # remove any timezone info - put everything onto UTC.
        flt_time = flt_time.tz_convert("UTC").tz_localize(None)

    fit_time = flt_time - pd.Timedelta(hours=6)

    era5_basepath = model_cfg["era5"]["basepath"]

    def build_era5_path(ts):
        year_dir = os.path.join(era5_basepath, f"{ts.year:04d}")
        filename = f"era4aim_{ts.strftime('%Y-%m-%dT%H')}Z.nc"
        return os.path.join(year_dir, filename)

    fit_path = build_era5_path(fit_time)
    flt_path = build_era5_path(flt_time)

    if not os.path.exists(fit_path):
        st.warning(
            "Reanalysis data are not available for this initialisation time. "
            "Please check which reanalysis files are available."
        )

        with st.expander("Details"):
            st.code(f"Missing file:\n{fit_path}")

        st.stop()


    if not os.path.exists(flt_path):
        st.warning(
            "Reanalysis data are not available for this forecast time. "
            "Please check which reanalysis files are available."
        )

        with st.expander("Details"):
            st.code(f"Missing file:\n{flt_path}")

        st.stop()


    ds_fit = xr.open_dataset(fit_path)
    ds_flt = xr.open_dataset(flt_path)

    # Ensure each dataset has a proper time coordinate
    if "time" not in ds_fit.coords:
        ds_fit = ds_fit.expand_dims(time=[fit_time])
    else:
        ds_fit = ds_fit.assign_coords(time=pd.to_datetime(ds_fit.time.values)) # ensures clean pandas datetime index

    if "time" not in ds_flt.coords:
        ds_flt = ds_flt.expand_dims(time=[flt_time])
    else:
        ds_flt = ds_flt.assign_coords(time=pd.to_datetime(ds_flt.time.values))

    # If files contain more than one time, select the requested one
    if ds_fit.sizes.get("time", 1) > 1:
        ds_fit = ds_fit.sel(time=fit_time)

    if ds_flt.sizes.get("time", 1) > 1:
        ds_flt = ds_flt.sel(time=flt_time)

    # Make sure both still have a time dimension before concat
    if "time" not in ds_fit.dims:
        ds_fit = ds_fit.expand_dims(time=[fit_time])
    if "time" not in ds_flt.dims:
        ds_flt = ds_flt.expand_dims(time=[flt_time])

    ds_pair = xr.concat([ds_fit, ds_flt], dim="time")
    ds_pair = ds_pair.assign_coords(time=[fit_time, flt_time])

    if ds_pair.sizes["time"] != 2:
        raise ValueError(
            f"Could not assemble both fit={fit_time} and flt={flt_time} datasets."
        )

    return ds_pair

