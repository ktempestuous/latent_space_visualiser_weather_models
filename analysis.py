# analysis.py
#
# Analysis functions (no Streamlit). Arrays follow the conventions:
#   latent at one step:        (nodes, latent_dim)
#   latent at several steps:   (steps, nodes, latent_dim)
#   latent time series:        (times, nodes, latent_dim)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = 111.0  # used to convert the region radius in degrees to km


# =========================================================
# Region selection
# =========================================================

def great_circle_km(lat, lon, center_lat, center_lon):
    """Haversine distance (km) from a centre point to every (lat, lon)."""
    lat_rad, lon_rad = np.radians(lat), np.radians(lon)
    clat, clon = np.radians(center_lat), np.radians(center_lon)
    a = np.sin((lat_rad - clat) / 2) ** 2 + np.cos(clat) * np.cos(lat_rad) * np.sin((lon_rad - clon) / 2) ** 2
    return EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(a))


def nodes_within_radius(lat, lon, center_lat, center_lon, radius_deg):
    """Indices of mesh nodes within radius_deg (great-circle, 1° = 111 km) of the centre."""
    return np.where(great_circle_km(lat, lon, center_lat, center_lon) <= radius_deg * KM_PER_DEG)[0]


def nearest_node(lat, lon, center_lat, center_lon):
    """Index of the mesh node closest to a point."""
    return int(np.argmin(great_circle_km(lat, lon, center_lat, center_lon)))


def geodesic_circle(center_lat, center_lon, radius_deg, n=241):
    """
    Points on the circle of great-circle radius radius_deg (1° = 111 km) around a centre,
    i.e. exactly the boundary used by nodes_within_radius. Longitudes in [-180, 180].
    """
    d = radius_deg * KM_PER_DEG / EARTH_RADIUS_KM
    lat1, lon1 = np.radians(center_lat), np.radians(center_lon)
    bearing = np.linspace(0, 2 * np.pi, n)
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(bearing))
    lon2 = lon1 + np.arctan2(np.sin(bearing) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2))
    lon2 = (np.degrees(lon2) + 180) % 360 - 180
    return np.degrees(lat2), lon2


# =========================================================
# Top channels
# =========================================================

def top_channels(latent_region, n_top):
    """
    Channels with the largest absolute activation in the region.
    latent_region: (nodes_in_region, latent_dim). Returns indices, strongest first.
    """
    abs_max = np.max(np.abs(latent_region), axis=0)
    return np.argsort(abs_max)[-n_top:][::-1]


def node_top_channels(latent_node, n_top):
    """Channels with the largest absolute value at a single node: (indices, values)."""
    idx = np.argsort(np.abs(latent_node))[-n_top:][::-1]
    return idx, latent_node[idx]


# =========================================================
# Cosine similarity
# =========================================================

COSINE_REFERENCES = {
    "first": "First node in region (as in the paper)",
    "nearest": "Nearest node to the centre",
    "mean": "Mean over the region",
}


def reference_vector(latent_step, region_nodes, mode="first", center_node=None):
    """
    Reference latent vector of a region at one processor step.
    latent_step: (nodes, latent_dim)
    """
    if mode == "first":
        return latent_step[region_nodes[0]]
    if mode == "nearest":
        return latent_step[center_node]
    if mode == "mean":
        return latent_step[region_nodes].mean(axis=0)
    raise ValueError(f"Unknown reference mode: {mode}")


def cosine_similarity_map(latents, reference):
    """Cosine similarity between a reference vector and every node: latents (nodes, D) -> (nodes,)."""
    ref = reference / np.linalg.norm(reference)
    nodes = latents / np.linalg.norm(latents, axis=1, keepdims=True)
    return np.sum(nodes * ref, axis=1)


# =========================================================
# PCA
# =========================================================

def fit_pca(X_fit, n_pcs, X_transform=None):
    """
    Fit PCA on X_fit (samples, features) and transform X_transform (default X_fit).
    Returns (pca, scores, explained_variance_dataframe).
    """
    n_samples, n_features = X_fit.shape
    max_pcs = min(n_samples, n_features)
    if n_pcs > max_pcs:
        raise ValueError(
            f"PCA cannot be computed with {n_pcs} components: only {n_samples} mesh nodes are "
            f"selected, so at most {max_pcs} components are possible. Reduce the number of PCs "
            "or select a larger region."
        )
    pca = PCA(n_components=n_pcs)
    pca.fit(X_fit)
    scores = pca.transform(X_fit if X_transform is None else X_transform)
    explained = pd.DataFrame({
        "Principal Component": [f"PC{i}" for i in range(n_pcs)],
        "Explained Variance (%)": [f"{v:.2f}" for v in pca.explained_variance_ratio_ * 100],
    })
    return pca, scores, explained


ORDINALS = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th"]


def pca_loadings_table(pca, n_channels=6):
    """
    The channels with the largest weight (loading) in each PC, strongest first.
    Each cell reads "channel (weight)"; the weights of one PC are the entries of its
    unit-length direction vector in channel space (their squares sum to 1).
    """
    rows = []
    for pc_idx, loadings in enumerate(pca.components_):
        top = np.argsort(np.abs(loadings))[::-1][:n_channels]
        row = {"PC": f"PC{pc_idx}"}
        for rank, ch in enumerate(top):
            row[ORDINALS[rank]] = f"{ch} ({loadings[ch]:+.3f})"
        rows.append(row)
    return pd.DataFrame(rows)


def pc_summary(pca, pc, n_channels=4):
    """One line for a PC: explained variance and its strongest channels (for the PDF)."""
    loadings = pca.components_[pc]
    top = np.argsort(np.abs(loadings))[::-1][:n_channels]
    channels = ", ".join(f"{ch} ({loadings[ch]:+.3f})" for ch in top)
    return {"Explained variance": f"{pca.explained_variance_ratio_[pc] * 100:.1f} %",
            "Strongest channels (weight)": channels}


# =========================================================
# Time series analyses
# =========================================================

def track_feature(latents, lat, lon, start_node, reference, search_radius_deg):
    """
    Follow a latent 'fingerprint' through time.

    latents:   (times, nodes, D) at one processor step
    reference: (D,) reference vector (e.g. the region at the first time)
    At every time the node with the highest cosine similarity within
    search_radius_deg of the previous position is chosen.
    Returns dict with "nodes" (times,), "similarity" (times,) and "maps" (times, nodes).
    """
    n_times = latents.shape[0]
    maps = np.empty(latents.shape[:2], dtype=np.float32)
    nodes = np.empty(n_times, dtype=int)
    best_sim = np.empty(n_times, dtype=np.float32)
    current = start_node
    for t in range(n_times):
        maps[t] = cosine_similarity_map(latents[t], reference)
        candidates = nodes_within_radius(lat, lon, lat[current], lon[current], search_radius_deg)
        if len(candidates) == 0:
            candidates = np.arange(latents.shape[1])
        current = int(candidates[np.argmax(maps[t, candidates])])
        nodes[t], best_sim[t] = current, maps[t, current]
    return {"nodes": nodes, "similarity": best_sim, "maps": maps}


def eof_pca(fit_samples, n_pcs, latents, max_fit_samples=150_000, seed=0):
    """
    PCA over many times (EOF analysis).

    fit_samples: (samples, D) latent vectors pooled over times (e.g. region nodes x times)
    latents:     (times, nodes, D) to project (transformed one time at a time)
    Returns (pca, scores (times, nodes, n_pcs) float32, explained_variance_dataframe).
    """
    if len(fit_samples) > max_fit_samples:
        rng = np.random.default_rng(seed)
        fit_samples = fit_samples[rng.choice(len(fit_samples), max_fit_samples, replace=False)]
    pca, _, explained = fit_pca(fit_samples, n_pcs)
    scores = np.stack([pca.transform(latents[t]).astype(np.float32) for t in range(latents.shape[0])])
    return pca, scores, explained


def pearson_over_time(a, b):
    """Correlation over the time axis for every column: a, b (times, n) -> (n,). NaN where constant."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denom = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (a * b).sum(axis=0) / denom, np.nan)


def era5_at_nodes(fields, lat_idx, lon_idx):
    """Sample ERA5 fields (times, nlat, nlon) at mesh nodes -> (times, nodes)."""
    return fields[:, lat_idx, lon_idx]


def variable_ranking(channel_region, era5_region_by_var):
    """
    How closely a channel follows each weather variable inside a region.
    channel_region: (times, region nodes); era5_region_by_var: {label: (times, region nodes)}
    Returns DataFrame sorted by mean |r|.
    """
    rows = []
    for label, values in era5_region_by_var.items():
        r = pearson_over_time(channel_region, values)
        rows.append({"Variable": label, "mean |r| in region": np.nanmean(np.abs(r)),
                     "mean r in region": np.nanmean(r)})
    return pd.DataFrame(rows).sort_values("mean |r| in region", ascending=False).reset_index(drop=True)


def channel_ranks(latent_region, channels):
    """
    Rank (1 = most active) of selected channels among all channels at every time,
    by maximum |activation| in the region. latent_region (times, region nodes, D) -> (len(channels), times).
    """
    abs_max = np.abs(latent_region).max(axis=1)                  # (times, D)
    order = np.argsort(-abs_max, axis=1)                          # most active first
    ranks = np.empty_like(order)
    rows = np.arange(order.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, order.shape[1] + 1)[None, :]
    return ranks[:, channels].T


def static_dynamic_scores(latents):
    """
    For every channel: variation over time (averaged over nodes) divided by variation
    across the globe (averaged over times). Low = static (geography), high = dynamic (weather).
    latents: (times, nodes, D). Computed in one pass over time to save memory.
    """
    n_times = latents.shape[0]
    mean = np.zeros(latents.shape[1:], dtype=np.float64)
    m2 = np.zeros(latents.shape[1:], dtype=np.float64)
    spatial = np.zeros(latents.shape[2], dtype=np.float64)
    for t in range(n_times):
        x = latents[t].astype(np.float64)
        spatial += x.std(axis=0)
        delta = x - mean
        mean += delta / (t + 1)
        m2 += delta * (x - mean)
    temporal = np.sqrt(m2 / max(n_times, 1)).mean(axis=0)
    spatial /= n_times
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(spatial > 0, temporal / spatial, np.nan)
    return pd.DataFrame({"Channel": np.arange(latents.shape[2]), "Temporal std": temporal,
                         "Spatial std": spatial, "Dynamic score": score})
