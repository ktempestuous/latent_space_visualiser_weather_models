# app_config.py
#
# Central configuration: data paths, model definitions and app defaults.
# Data loading lives in data_loading.py; per-format latent readers live in
# graphcast_structure_<n>.py and are registered in STRUCTURES below.

import json
from pathlib import Path

import graphcast_structure_1
import graphcast_structure_2

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
# Local, machine-specific paths.json (gitignored) takes precedence;
# otherwise fall back to the demo-data config shipped with the repo.
_APP_DIR = Path(__file__).resolve().parent
LOCAL_CONFIG_PATH = _APP_DIR / "paths.json"
EXAMPLE_CONFIG_PATH = _APP_DIR / "paths.example.json"
CONFIG_PATH = LOCAL_CONFIG_PATH if LOCAL_CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH

# ERA5 file name relative to era5_basepath, formatted with the valid time t.
# Default: one file per time in yearly folders (era4aim). Override per model
# with "era5_file_template" in paths.json, e.g. monthly files:
#   "Graphcast_small_processed_input_{t:%Y%m}.nc"
DEFAULT_ERA5_FILE_TEMPLATE = "{t:%Y}/era4aim_{t:%Y-%m-%dT%H}Z.nc"


def load_paths():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Missing paths.json and paths.example.json. "
            "Copy paths.example.json to paths.json and edit it."
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


PATHS = load_paths()

# ---------------------------------------------------------
# Latent file structures: name -> reader module
# Each module provides index_times(model_cfg), available_steps(model_cfg)
# and load_step(model_cfg, location, step, batch_num).
# ---------------------------------------------------------
STRUCTURES = {
    "graphcast_structure_1": graphcast_structure_1,
    "graphcast_structure_2": graphcast_structure_2,
}

# ---------------------------------------------------------
# App defaults
# ---------------------------------------------------------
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
    "default_use_translator": True,
    "default_n_top": 9,
}

# ---------------------------------------------------------
# Models
# ---------------------------------------------------------
# Optional models are only registered when their paths are configured in
# paths.json, so the demo config (graphcast_small only) keeps working.
MODEL_DEFINITIONS = {
    "graphcast_small": {"label": "GraphCast small", "structure": "graphcast_structure_1"},
    "graphcast_small_2020": {"label": "GraphCast small 2020", "structure": "graphcast_structure_2"},
    "graphcast_op": {"label": "GraphCast operational", "structure": "graphcast_structure_2"},
    "graphcast_std": {"label": "GraphCast standard", "structure": "graphcast_structure_2"},
}


def _build_model(key, definition, paths):
    return {
        "key": key,
        "label": definition["label"],
        "latent": {
            "dir": paths["latent_dir"],
            "translator_dir": paths["translator_dir"],
            "structure": definition["structure"],
            "use_translator_default": True,
            "processor_step_max": 16,
        },
        "era5": {
            "basepath": paths["era5_basepath"],
            "file_template": paths.get("era5_file_template", DEFAULT_ERA5_FILE_TEMPLATE),
        },
        "graph_coords_filepath": paths["graph_coords_filepath"],
        "translator_template": "translator_matrix_{step}_gnn.npz",
        "timestep_start_hour": 12,
        "timestep_hours": 6,
    }


MODELS = {
    key: _build_model(key, definition, PATHS[key])
    for key, definition in MODEL_DEFINITIONS.items()
    if key in PATHS
}
