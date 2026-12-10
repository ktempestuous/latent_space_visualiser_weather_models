# Graphcast structure 2 #
# One file per forecast time:
#   all_latents_<YYYY>-<MM>-<DD>-<HH>-<MM>.npz
# containing arrays step_<n> of shape (nodes, batch, latent_dim).
# Used by graphcast_small_2020, graphcast_op and graphcast_std.
#
# Only the requested step_<n> arrays are decompressed, not the whole file.

import os
import re

import numpy as np
import pandas as pd

FILE_PATTERN = re.compile(r"all_latents_(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.npz")
STEP_KEY = re.compile(r"step_(\d+)")
EXPECTED_FILES = "all_latents_<YYYY>-<MM>-<DD>-<HH>-<MM>.npz"


def index_times(model_cfg):
    """
    Map every available forecast time to its file.

    Returns: dict {pd.Timestamp (UTC): filename}
    """
    index = {}
    for f in os.listdir(model_cfg["latent"]["dir"]):
        m = FILE_PATTERN.fullmatch(f)
        if m:
            y, mo, d, h, mi = map(int, m.groups())
            index[pd.Timestamp(y, mo, d, h, mi, tz="UTC")] = f
    return index


def available_steps(model_cfg):
    """Sorted list of processor steps stored in the files."""
    index = index_times(model_cfg)
    if not index:
        return []
    first = os.path.join(model_cfg["latent"]["dir"], next(iter(index.values())))
    with np.load(first) as npz:
        return sorted(int(STEP_KEY.fullmatch(k).group(1)) for k in npz.files if STEP_KEY.fullmatch(k))


def load_step(model_cfg, location, step, batch_num=0):
    """
    Load the raw latent state (no translator) of one processor step at one time.

    location: filename from index_times
    Returns: np.ndarray (nodes, latent_dim), float32
    """
    filepath = os.path.join(model_cfg["latent"]["dir"], location)
    with np.load(filepath) as npz:
        key = f"step_{step}"
        if key not in npz.files:
            raise KeyError(f"{key} not found in {filepath}")
        arr = npz[key]  # (nodes, batch, latent_dim)

    if arr.ndim != 3:
        raise ValueError(f"{key} in {filepath} has shape {arr.shape}, expected (nodes, batch, latent_dim)")
    if batch_num >= arr.shape[1]:
        raise IndexError(f"batch_num={batch_num} out of bounds for {key} with shape {arr.shape}")
    return np.asarray(arr[:, batch_num, :], dtype=np.float32)
