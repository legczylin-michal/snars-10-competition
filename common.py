from collections import defaultdict

import networkx as nx
import numpy as np


def modularity(G, P):
    """
        G - nx.Graph - graph
        P - dict - partition {node: community_id}
    """

    m = G.size(weight="weight")

    if m == 0:
        return 0.0

    A = nx.to_numpy_array(G)
    k = np.sum(A, axis=1)

    Q = 0.0
    for i, u in enumerate(G):
        for j, v in enumerate(G):
            Q += (A[i, j] - k[i] * k[j] / (2 * m)) * int(P[u] == P[v])

    return Q / (2 * m)


def clustered_layout(G, P):
    communities = defaultdict(set)
    for node, community in P.items():
        communities[community].add(node)

    n = len(communities)
    pos = {}

    for i, (community_id, community_nodes) in enumerate(communities.items()):
        angle = i / n * 2 * np.pi

        G_sub = G.subgraph(community_nodes)

        pos_sub = nx.spring_layout(G_sub)
        pos_sub_a = np.array(list(pos_sub.values()))
        center = pos_sub_a.mean(axis=0)
        pos_sub_a = pos_sub_a - center
        radius = np.max(np.linalg.norm(pos_sub_a, axis=1))
        move_vector = np.array([np.cos(angle), np.sin(angle)]) * 2
        pos_sub_a = pos_sub_a + move_vector

        for i, node in enumerate(pos_sub.keys()):
            pos[node] = pos_sub_a[i]

    return pos
