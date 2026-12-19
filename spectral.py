import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

from common import modularity


def laplacian_matrix(G, eps):
    A = nx.to_numpy_array(G)
    d = np.sum(A, axis=1)
    d = np.where(d > 0, d, eps)
    D_sqrt_inv = np.diag(1 / np.sqrt(d))

    return np.diag(np.ones(len(G))) - D_sqrt_inv @ A @ D_sqrt_inv


def eigengap(G, eps):
    L = laplacian_matrix(G, eps)
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    g = eigenvalues[1:] - eigenvalues[:-1]

    return np.argmax(g) + 1


def spectral(G, k, eps=1e-8):
    L = laplacian_matrix(G, eps)
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    X = eigenvectors[:, :k]

    X_norm = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = np.where(X_norm > 0, X_norm, eps)

    Y = X / X_norm

    model = KMeans(n_clusters=k)
    labels = model.fit_predict(Y)

    return labels, X


def silhouette(G, eps):
    scores = {}
    for k in range(2, len(G)):
        labels, embeddings = spectral(G, k)

        score = []
        for node in range(len(G)):
            if len(np.argwhere(labels == labels[node])) == 1:
                score.append(0)
                continue

            label2distance = {}
            for label in np.unique(labels):
                idx = np.argwhere(labels == label)[:, 0]
                idx = np.delete(idx, np.argwhere(idx == node))

                if len(idx) == 0:
                    label2distance[label] = 0
                else:
                    label2distance[label] = np.mean(np.linalg.norm(embeddings[node] - embeddings[idx], axis=1))

            a_i = label2distance[labels[node]]
            b_i = np.min([value for label, value in label2distance.items() if label != labels[node]])

            s_i = (b_i - a_i) / np.max([a_i, b_i])

            score.append(s_i)

        scores[k] = np.mean(score)

    return np.stack([list(scores.keys()), list(scores.values())]).T


def modularity_measure(G, eps):
    scores = {}
    for k in range(1, len(G) + 1):
        labels, embeddings = spectral(G, k)

        P = {node: labels[i] for i, node in enumerate(G)}

        scores[k] = modularity(G, P)

    return np.stack([list(scores.keys()), list(scores.values())]).T
