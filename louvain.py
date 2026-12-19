import random
from collections import defaultdict

import networkx as nx

from common import modularity


def move_nodes(G, P):
    """
        G - nx.Graph - graph
        P - dict - partition {node: community_id}
    """

    communities = defaultdict(set)
    for node, community in P.items():
        communities[community].add(node)

    improved = True
    while improved:
        improved = False

        Q_cur = modularity(G, P)

        nodes = list(G.nodes())
        random.shuffle(nodes)

        for u in nodes:
            current_community = P[u]

            communities[current_community].remove(u)
            if len(communities[current_community]) == 0:
                del communities[current_community]

            neighbours_communities = set(P[v] for v in G[u])
            best_delta = 0
            best_community = current_community

            for c in neighbours_communities:
                P[u] = c
                communities[c].add(u)

                Q_new = modularity(G, P)

                communities[c].remove(u)
                P[u] = current_community

                delta = Q_new - Q_cur
                if delta > best_delta:
                    best_delta = delta
                    best_community = c

            if best_community != current_community:
                P[u] = best_community
                communities[best_community].add(u)
                improved = True
            else:
                communities[current_community].add(u)

    return P


def aggregate_graph(G, P):
    """
        G - nx.Graph - graph
        P - dict - partition {node: community_id}
    """

    result = nx.Graph()

    for community in set(P.values()):
        result.add_node(community)

    for u, v, data in G.edges(data=True):
        u_community = P[u]
        v_community = P[v]
        weight = data.get("weight", 1.0)

        if result.has_edge(u_community, v_community):
            result[u_community][v_community]["weight"] += weight
        else:
            result.add_edge(u_community, v_community, weight=weight)

    return result


def singleton_partition(G):
    return {node: i for i, node in enumerate(G)}


def louvain(G, max_iter=500):
    history = []
    P = singleton_partition(G)

    for _ in range(max_iter):
        P = move_nodes(G, P)
        history.append(P.copy())

        if len(set(P.values())) == len(G):
            break

        G = aggregate_graph(G, P)
        P = singleton_partition(G)

    return history


def decode_history(history):
    result = {}

    for node in history[0].keys():
        result[node] = [history[0][node]]

    for node in result.keys():
        for t in range(1, len(history) - 1):
            P = history[t]

            result[node].append(P[result[node][-1]])

    return result


def reset_communities_ids(P):
    communities = sorted(set(P.values()))
    mapping = {community_id: new_id for new_id, community_id in enumerate(communities)}
    return {node: mapping[community_id] for node, community_id in P.items()}
