# Graphcast structure 1 #
# One file per processor step and month:
#   latent_mesh_step_<step>_<YYYY>_<MM>.npz
# containing one array of shape (timesteps, nodes, batch, latent_dim).
# Timestep i of a month corresponds to <YYYY>-<MM>-01 <timestep_start_hour> UTC + i * 6 h.
# Used by graphcast_small (2016-2017, as in the paper).
#
# The arrays are stored uncompressed, so they are memory-mapped: only the
# requested timestep is read from disk instead of the whole (~2.4 GB) file.

import os
import re
import zipfile

import numpy as np
import pandas as pd
from numpy.lib import format as npy_format

FILE_PATTERN = re.compile(r"latent_mesh_step_(\d+)_(\d{4})_(\d{2})\.npz")
EXPECTED_FILES = "latent_mesh_step_<step>_<YYYY>_<MM>.npz"


def _scan(latent_dir):
    """Return {(year, month): {step: filename}} for all latent files in latent_dir."""
    files = {}
    for f in os.listdir(latent_dir):
        m = FILE_PATTERN.fullmatch(f)
        if m:
            step, year, month = map(int, m.groups())
            files.setdefault((year, month), {})[step] = f
    return files


def _read_npy_header(fh):
    version = npy_format.read_magic(fh)
    if version == (1, 0):
        return npy_format.read_array_header_1_0(fh)
    return npy_format.read_array_header_2_0(fh)


def _open_array(path):
    """
    Open the first array in an .npz file.
    Uncompressed members are memory-mapped (fast random access); compressed
    members fall back to a full np.load.
    """
    with zipfile.ZipFile(path) as zf:
        info = zf.infolist()[0]
    if info.compress_type != zipfile.ZIP_STORED:
        with np.load(path) as npz:
            return npz[npz.files[0]]

    with open(path, "rb") as fh:
        # Skip the zip local file header to reach the .npy data
        fh.seek(info.header_offset)
        local_header = fh.read(30)
        name_len = int.from_bytes(local_header[26:28], "little")
        extra_len = int.from_bytes(local_header[28:30], "little")
        fh.seek(info.header_offset + 30 + name_len + extra_len)
        shape, fortran_order, dtype = _read_npy_header(fh)
        offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset,
                     order="F" if fortran_order else "C")


def index_times(model_cfg):
    """
    Map every available forecast time to where it is stored.

    Returns: dict {pd.Timestamp (UTC): (year, month, time_index)}
    """
    latent_dir = model_cfg["latent"]["dir"]
    start_hour = model_cfg["timestep_start_hour"]
    step_hours = model_cfg["timestep_hours"]

    index = {}
    for (year, month), steps in _scan(latent_dir).items():
        first_file = os.path.join(latent_dir, steps[min(steps)])
        n_times = _open_array(first_file).shape[0]
        start = pd.Timestamp(year, month, 1, start_hour, tz="UTC")
        for i in range(n_times):
            index[start + pd.Timedelta(hours=step_hours * i)] = (year, month, i)
    return index


def available_steps(model_cfg):
    """Sorted list of processor steps available on disk."""
    files = _scan(model_cfg["latent"]["dir"])
    if not files:
        return []
    return sorted(next(iter(files.values())).keys())


def load_step(model_cfg, location, step, batch_num=0):
    """
    Load the raw latent state (no translator) of one processor step at one time.

    location: (year, month, time_index) from index_times
    Returns: np.ndarray (nodes, latent_dim), float32
    """
    year, month, time_index = location
    files = _scan(model_cfg["latent"]["dir"])[(year, month)]
    if step not in files:
        raise FileNotFoundError(
            f"No latent file for processor step {step} in {year}-{month:02d} "
            f"(expected files named {EXPECTED_FILES})"
        )
    arr = _open_array(os.path.join(model_cfg["latent"]["dir"], files[step]))
    return np.array(arr[time_index, :, batch_num, :], dtype=np.float32)
