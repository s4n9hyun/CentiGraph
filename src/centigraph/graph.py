"""Spatial graphs and the two neighbourhood views of a focal cell [paper 3.1, C.3].

- Directed spatial kNN graph, k = 8 (k reduced to n-1 for samples with fewer than nine cells); self matches removed.
- Local view: the focal cell A and its outgoing 1-hop neighbours (at most 9 cells).
- Global view: breadth-first along outgoing edges for 4 hops, capped at 134 cells (A first, then BFS order).
"""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

K = 8
GLOBAL_HOPS = 4
GLOBAL_CAP = 134


def knn_graph(xy: np.ndarray, k: int = K) -> np.ndarray:
    """Outgoing neighbour indices [n, k'] with k' = min(k, n-1); row i never contains i."""
    n = len(xy)
    kk = min(k, n - 1)
    if kk <= 0:
        return np.zeros((n, 0), dtype=np.int64)
    _, idx = cKDTree(xy).query(xy, k=min(kk + 1, n))
    idx = np.asarray(idx).reshape(n, -1)
    out = np.empty((n, kk), dtype=np.int64)
    for i in range(n):                       # remove the self match by node identity, not by position 0
        row = idx[i][idx[i] != i][:kk]
        if len(row) < kk:                    # duplicated coordinates can push i out of the first k+1
            row = np.concatenate([row, np.setdiff1d(np.arange(n), np.append(row, i))[:kk - len(row)]])
        out[i] = row
    return out


def local_view(nbr: np.ndarray, a: int) -> np.ndarray:
    return np.concatenate([[a], nbr[a]]).astype(np.int64)


def global_view(nbr: np.ndarray, a: int, hops: int = GLOBAL_HOPS, cap: int = GLOBAL_CAP) -> np.ndarray:
    seen = {a}
    order = [a]
    q = deque([(a, 0)])
    while q and len(order) < cap:
        u, d = q.popleft()
        if d == hops:
            continue
        for v in nbr[u]:
            v = int(v)
            if v not in seen:
                seen.add(v)
                order.append(v)
                if len(order) >= cap:
                    break
                q.append((v, d + 1))
    return np.asarray(order, dtype=np.int64)


def adjacency_within(nbr: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """[m, m] bool: an outgoing kNN edge between the two nodes in either direction."""
    pos = {int(v): i for i, v in enumerate(nodes)}
    m = len(nodes)
    adj = np.zeros((m, m), dtype=bool)
    for i, u in enumerate(nodes):
        for v in nbr[u]:
            j = pos.get(int(v))
            if j is not None:
                adj[i, j] = adj[j, i] = True
    return adj
