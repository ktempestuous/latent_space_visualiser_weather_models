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


def pca_loadings_table(pca, n_channels=6):
    """Top contributing latent channels per PC, as in the original app."""
    rows = []
    for pc_idx, loadings in enumerate(pca.components_):
        top = np.argsort(np.abs(loadings))[::-1][:n_channels]
        row = {"PC": f"PC{pc_idx}"}
        for rank, ch in enumerate(top, start=1):
            row[f"Ch {rank}"] = f"{ch} ({loadings[ch]:+.3f})"
        rows.append(row)
    return pd.DataFrame(rows)
