import numpy as np
import pytest
from sklearn.datasets import make_blobs

import embedding as em

X, _ = make_blobs(n_samples=300, n_features=10, centers=4, random_state=0)
X = X.astype(np.float32)


@pytest.mark.parametrize("method", list(em.METHODS))
def test_methods_reproducible(method):
    ok, msg = em.method_available(method)
    if not ok:
        pytest.skip(msg)
    Y1, _ = em.run_embedding(method, X)
    Y2, _ = em.run_embedding(method, X)
    assert Y1.shape == (300, 2)
    np.testing.assert_allclose(Y1, Y2)
    assert 0 <= em.knn_preservation(X, Y1) <= 1
    assert 0 <= em.random_triplet_accuracy(X, Y1) <= 1


def test_clustering_and_summary():
    labels, _ = em.cluster(X, "kmeans", k=4)
    assert len(set(labels)) == 4
    labels_h, _ = em.cluster(X, "hdbscan", min_cluster_size=20)
    assert labels_h.shape == (300,)
    table = em.cluster_summary(labels, np.zeros(300), X, region_mask=np.zeros(300, bool))
    assert {"Cluster", "Nodes", "Mean latitude", "In region (%)", "Most distinctive channels"} <= set(table.columns)
