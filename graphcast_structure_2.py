# Graphcast structure 2 functions #
# One file per forecast time: all_latents_<YYYY>-<MM>-<DD>-<HH>-<MM>.npz,
# containing arrays step_<n> of shape (nodes, batch, latent_dim).
# Used by graphcast_small_2020, graphcast_op and graphcast_std.
import streamlit as st
import re
import os
import pandas as pd
import numpy as np
from utils import apply_translator

def get_available_months_gc_2(model_cfg):
    latent_dir = model_cfg["latent"]["dir"]
    latent_label = model_cfg["latent"]["label"]   # e.g. "flt"
    pattern = re.compile(r"all_latents_(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.npz")

    months = []
    for f in os.listdir(latent_dir):
        m = pattern.fullmatch(f)
        if m:
            year, month, _, _, _ = m.groups()
            months.append((int(year), int(month)))

    return sorted(set(months))

def get_available_times_gc_2(year, month, model_cfg):
    if year is None or month is None:
        raise ValueError(
            f"Invalid year/month passed to get_available_times_gc_2: "
            f"year={year}, month={month}"
        )

    latent_dir = model_cfg["latent"]["dir"]
    pattern = re.compile(r"all_latents_(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.npz")

    times = []
    for f in os.listdir(latent_dir):
        m = pattern.fullmatch(f)
        if m:
            y, mo, d, h, mi = map(int, m.groups())
            if y == year and mo == month:
                times.append(pd.Timestamp(y, mo, d, h, mi, tz="UTC"))

    return sorted(times)

def load_latent_gc_2(flt_time, model_cfg, batch_num=0, use_translator=False):
    latent_dir = model_cfg["latent"]["dir"]
    translator_dir = model_cfg["latent"]["translator_dir"]

    year = flt_time.year
    month = flt_time.month

    # Build expected filename from forecast time
    flt_time = pd.Timestamp(flt_time)
    if flt_time.tz is not None:
        flt_time = flt_time.tz_convert("UTC")

    filename = f"all_latents_{flt_time.strftime('%Y-%m-%d-%H-%M')}.npz"
    filepath = os.path.join(latent_dir, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Latent file not found: {filepath}")

    latent_list = []
    steps = []

    with np.load(filepath) as gc:
        step_keys = sorted(
            [k for k in gc.files if re.fullmatch(r"step_\d+", k)],
            key=lambda k: int(k.split("_")[1]),
        )

        if not step_keys:
            raise ValueError(f"No step_* arrays found in {filepath}")

        for key in step_keys:
            step = int(key.split("_")[1])

            arr = gc[key]  # expected shape: (nodes, batch, latent_dim)

            if arr.ndim != 3:
                raise ValueError(
                    f"{key} in {filepath} has shape {arr.shape}, expected 3 dims "
                    "(nodes, batch, latent_dim)"
                )

            if batch_num >= arr.shape[1]:
                raise IndexError(
                    f"batch_num={batch_num} out of bounds for {key} with shape {arr.shape}"
                )

            latent_t = arr[:, batch_num, :]  # -> (nodes, latent_dim)

            if use_translator and step != 16:
                translator_file = os.path.join(
                    translator_dir,
                    f"translator_matrix_{step}_gnn.npz"
                )
                latent_t = apply_translator(latent_t, translator_file)

            latent_list.append(latent_t)
            steps.append(step)

    latent_out = np.stack(latent_list, axis=0)  # (steps, nodes, latent_dim)

    # kept for compatibility with existing app code
    time_index = 0

    return latent_out, steps, time_index
