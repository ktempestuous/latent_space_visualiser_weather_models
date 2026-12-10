# embedding.py
#
# 2-D embeddings of latent vectors (PaCMAP, t-SNE, UMAP, TriMap), clustering and
# label-free quality scores. Defaults and settings follow Wang, Huang, Rudin &
# Shaposhnik (2021), "Understanding How Dimension Reduction Tools Work", JMLR 22.
# No Streamlit in this module.

import importlib
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

# ---------------------------------------------------------
# Methods and their settings
# ---------------------------------------------------------
# Each parameter: (name, label, kind, default, min, max, step, help, advanced)
METHODS = {
    "pacmap": {
        "label": "PaCMAP",
        "module": "pacmap",
        "params": [
            ("n_neighbors", "n_neighbors", "int", 10, 2, 50, 1,
             "Number of near neighbours each point keeps close (paper tested 5/10/20).", False),
            ("MN_ratio", "MN_ratio", "float", 0.5, 0.1, 2.0, 0.1,
             "Mid-near pairs per neighbour; these shape the global layout.", False),
            ("FP_ratio", "FP_ratio", "float", 2.0, 0.5, 5.0, 0.5,
             "Further pairs per neighbour; these push unrelated points apart.", False),
            ("num_iters", "iterations", "int", 450, 250, 1500, 50, "Total optimisation iterations.", True),
            ("init", "initialisation", "choice", "pca", ["pca", "random"], None, None,
             "Starting layout; PCA is faster and more stable.", True),
        ],
    },
    "tsne": {
        "label": "t-SNE",
        "module": "openTSNE",
        "params": [
            ("perplexity", "perplexity", "float", 30.0, 5.0, 100.0, 5.0,
             "Effective neighbourhood size (paper tested 10/20/40).", False),
            ("n_iter", "iterations", "int", 750, 250, 2000, 50, "Optimisation iterations.", True),
            ("init", "initialisation", "choice", "pca", ["pca", "random"], None, None,
             "Starting layout; PCA keeps more of the global structure.", True),
        ],
    },
    "umap": {
        "label": "UMAP",
        "module": "umap",
        "params": [
            ("n_neighbors", "n_neighbors", "int", 15, 2, 100, 1,
             "Size of the local neighbourhood graph (paper tested 10/20/40).", False),
            ("min_dist", "min_dist", "float", 0.1, 0.0, 0.99, 0.05,
             "How tightly points may be packed: small = compact clusters.", False),
            ("init", "initialisation", "choice", "spectral", ["spectral", "random"], None, None,
             "Starting layout.", True),
        ],
    },
    "trimap": {
        "label": "TriMap",
        "module": "trimap",
        "params": [
            ("n_inliers", "n_inliers", "int", 10, 3, 30, 1,
             "Nearest neighbours used to build triplets (paper tested 8/10/15).", False),
            ("n_outliers", "n_outliers", "int", 5, 1, 20, 1, "Non-neighbours sampled per neighbour.", False),
            ("n_random", "n_random", "int", 5, 1, 20, 1, "Random triplets per point.", True),
            ("n_iters", "iterations", "int", 400, 100, 1500, 50, "Optimisation iterations.", True),
        ],
    },
}

INSTALL_HINTS = {
    "pacmap": "pip install pacmap",
    "tsne": "pip install openTSNE",
    "umap": "pip install umap-learn",
    "trimap": "pip install -r requirements-optional.txt  (TriMap needs a C++ compiler for 'annoy')",
}


def default_params(method):
    return {p[0]: p[3] for p in METHODS[method]["params"]}


def method_available(method):
    """(available, message) for an embedding method."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importlib.import_module(METHODS[method]["module"])
        return True, ""
    except Exception as err:  # ImportError, or broken optional dependencies
        return False, f"{METHODS[method]['label']} is not installed ({err.__class__.__name__}). Install with: {INSTALL_HINTS[method]}"


# ---------------------------------------------------------
# Running an embedding
# ---------------------------------------------------------

def run_embedding(method, X, params=None, seed=0, n_jobs=8):
    """2-D embedding of X (samples, features). Returns (Y (samples, 2), seconds)."""
    p = {**default_params(method), **(params or {})}
    X = np.ascontiguousarray(X, dtype=np.float32)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "pacmap":
            import pacmap
            n_iters = int(p["num_iters"])
            model = pacmap.PaCMAP(n_components=2, n_neighbors=int(p["n_neighbors"]), MN_ratio=float(p["MN_ratio"]),
                                  FP_ratio=float(p["FP_ratio"]), num_iters=(100, 100, max(n_iters - 200, 50)),
                                  random_state=seed)
            Y = model.fit_transform(X, init=p["init"])
        elif method == "tsne":
            from openTSNE import TSNE
            Y = np.asarray(TSNE(n_components=2, perplexity=float(p["perplexity"]), n_iter=int(p["n_iter"]),
                                initialization=p["init"], random_state=seed, n_jobs=n_jobs).fit(X))
        elif method == "umap":
            import umap
            Y = umap.UMAP(n_components=2, n_neighbors=int(p["n_neighbors"]), min_dist=float(p["min_dist"]),
                          init=p["init"], random_state=seed).fit_transform(X)
        elif method == "trimap":
            Y = _run_trimap(X, p, seed)
        else:
            raise ValueError(f"Unknown embedding method: {method}")
    return np.asarray(Y, dtype=np.float32), time.time() - start


def _run_trimap(X, p, seed):
    """
    TriMap made reproducible: it has no seed argument and samples triplets in
    parallel numba threads, so neighbours are computed with scikit-learn and
    numba runs single-threaded with a seeded random state.
    """
    import numba
    import trimap

    @numba.njit
    def _seed(s):
        np.random.seed(s)

    n_inliers = int(p["n_inliers"])
    n_neighbors = min(n_inliers + 51, len(X))  # TriMap's own candidate count (+ the point itself)
    distances, indices = NearestNeighbors(n_neighbors=n_neighbors).fit(X).kneighbors(X)
    previous_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        np.random.seed(seed)
        _seed(seed)
        return trimap.TRIMAP(n_dims=2, n_inliers=n_inliers, n_outliers=int(p["n_outliers"]),
                             n_random=int(p["n_random"]), n_iters=int(p["n_iters"]), verbose=False,
                             knn_tuple=(indices, distances)).fit_transform(X)
    finally:
        numba.set_num_threads(previous_threads)


# ---------------------------------------------------------
# Clustering (on the input features, so all methods share the clusters)
# ---------------------------------------------------------

CLUSTER_METHODS = {"kmeans": "KMeans (choose k)", "hdbscan": "HDBSCAN (finds k itself)"}


def cluster(X, method="kmeans", k=8, min_cluster_size=50, seed=0):
    """Returns (labels for X, model). HDBSCAN marks noise as -1."""
    if method == "kmeans":
        model = KMeans(n_clusters=int(k), n_init=4, random_state=seed).fit(X)
        return model.labels_, model
    if method == "hdbscan":
        model = HDBSCAN(min_cluster_size=int(min_cluster_size)).fit(X)
        return model.labels_, model
    raise ValueError(f"Unknown clustering method: {method}")


def cluster_summary(labels, lat, latents=None, region_mask=None, n_channels=3):
    """
    Table per cluster: size, mean latitude, share inside the region and the channels
    that are most unusual in the cluster (mean activation relative to all points).
    latents: (samples, D) latent vectors of the same samples (optional).
    """
    rows = []
    if latents is not None:
        mu, sd = latents.mean(axis=0), latents.std(axis=0) + 1e-9
    for c in sorted(set(labels)):
        mask = labels == c
        row = {"Cluster": "noise" if c == -1 else int(c), "Nodes": int(mask.sum()),
               "Mean latitude": round(float(np.mean(lat[mask])), 1)}
        if region_mask is not None:
            row["In region (%)"] = round(100 * float(region_mask[mask].mean()), 1)
        if latents is not None:
            z = (latents[mask].mean(axis=0) - mu) / sd
            top = np.argsort(np.abs(z))[::-1][:n_channels]
            row["Most distinctive channels"] = ", ".join(f"{ch} ({z[ch]:+.1f}σ)" for ch in top)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Quality scores (label-free, as in the paper)
# ---------------------------------------------------------

def knn_preservation(X, Y, k=10, n_sample=2000, seed=0):
    """Local structure: average share of each point's k nearest neighbours in X that are also among its k nearest in Y."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_sample, len(X)), replace=False)
    nn_x = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X[idx], return_distance=False)[:, 1:]
    nn_y = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y[idx], return_distance=False)[:, 1:]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nn_x, nn_y)]))


def random_triplet_accuracy(X, Y, n_triplets=20000, seed=0):
    """Global structure: share of random triplets (i, j, l) whose distance order d(i,j) < d(i,l) is kept in 2-D."""
    rng = np.random.default_rng(seed)
    i, j, l = rng.integers(0, len(X), size=(3, n_triplets))

    def order(Z):
        return np.linalg.norm(Z[i] - Z[j], axis=1) < np.linalg.norm(Z[i] - Z[l], axis=1)

    valid = (i != j) & (i != l) & (j != l)
    return float(np.mean(order(X)[valid] == order(Y)[valid]))
