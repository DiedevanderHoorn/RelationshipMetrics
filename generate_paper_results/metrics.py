""" 
This file contains functions for each of the used metrics.

Most of the functions for calculating metrics have been taken from:
https://github.com/mespadoto/proj-quant-eval/
"""
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
import numpy as np
from scipy import stats


def metric_neighborhood_hit(X, y, k):
    """Calculate neighborhood hit.

    Args:
        X (np.ndarray): dataset
        y (np.ndarray): labels
        k (int): number of neighbors

    Returns:
        np.ndarray: fraction of k neighbors with the same label for each point
    """
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X, y)

    neighbors = knn.kneighbors(X, return_distance=False)

    return np.mean(
        np.mean(
            (y[neighbors] == np.tile(y.reshape((-1, 1)), k)).astype("uint8"), axis=1
        )
    ), np.mean(
             (y[neighbors] == np.tile(y.reshape((-1, 1)), k)).astype("uint8"), axis=1
         )



def metric_trustworthiness(X, k, D_high, D_low):
    """Calculate trustworthiness.

    Args:
        X (np.ndarray): dataset
        k (int): number of neighbors
        D_high (np.ndarray): pairwise distances between high dimensional data
        D_low (np.ndarray): pariwise distances between low dimensional data

    Returns:
        float: proportion of points that are close in D_high that are also close in D_low
    """
    n = X.shape[0]

    nn_orig = D_high.argsort()
    nn_proj = D_low.argsort()

    knn_orig = nn_orig[:, : k + 1][:, 1:]
    knn_proj = nn_proj[:, : k + 1][:, 1:]

    sum_i = 0

    for i in range(n):
        U = np.setdiff1d(knn_proj[i], knn_orig[i])

        sum_j = 0
        for j in range(U.shape[0]):
            sum_j += np.where(nn_orig[i] == U[j])[0] - k

        sum_i += sum_j

    return float((1 - (2 / (n * k * (2 * n - 3 * k - 1)) * sum_i)).squeeze())


def normalize(D):
    scaler = MinMaxScaler()
    D = scaler.fit_transform(D.reshape((-1, 1)))
    D = D.squeeze()
    return D


def normalized_stress(D_high, D_low):
    """Calculate normalized stress.

    Args:
        D_high (np.ndarray): pairwise distances between high dimensional data
        D_low (np.ndarray): pairwise distances between low dimensinional data

    Returns:
        np.ndarray: normalized stress
    """
    D_high = normalize(D_high)
    D_low = normalize(D_low)
    return np.sum((D_high - D_low) ** 2) / np.sum(D_high**2)


def metric_silhouette(X_embedded, labels):
    return silhouette_score(X_embedded, labels), silhouette_samples(X_embedded, labels)

def metric_continuity(X, k, D_high, D_low):
    """Calculate continuity.

    Args:
        X (np.ndarray): dataset
        k (int): number of neighbors
        D_high (np.ndarray): pairwise distances between high dimensional data
        D_low (np.ndarray): pairwise distances between low dimensional data

    Returns:
        float: proportion of points that are close in D_low that are also close in D_high
    """
    n = X.shape[0]

    nn_orig = D_high.argsort()
    nn_proj = D_low.argsort()

    knn_orig = nn_orig[:, : k + 1][:, 1:]
    knn_proj = nn_proj[:, : k + 1][:, 1:]

    sum_i = 0

    for i in range(n):
        V = np.setdiff1d(knn_orig[i], knn_proj[i])

        sum_j = 0
        for j in range(V.shape[0]):
            sum_j += np.where(nn_proj[i] == V[j])[0] - k

        sum_i += sum_j

    return float((1 - (2 / (n * k * (2 * n - 3 * k - 1)) * sum_i)).squeeze())

def metric_shepard_diagram_correlation(D_high, D_low):
    """Calculate Shepard Goodness.

    Args:
        D_high (np.ndarray): pairwise distances between high dimensional data
        D_low (np.ndarray): pairwise distances between low dimensional data

    Returns:
        float: Spearman correlation coefficient
    """
    return stats.spearmanr(D_high, D_low)[0]

