"""Token centres and node groups for the tokenizer (numpy/scipy, built once per case and cached).

The recipe's `data_prototype_cluster` tokenizer pools the k nearest nodes of each centre. With M centres
and k per group it can see at most M*k nodes (3-D config: 1024 x 32 = 32,768 of 131,072); the rest never
reach the encoder. `cover` chooses the fix:
  knn     the recipe: k nearest nodes per centre (overlapping, nodes outside every group unseen)
  attach  as src_stab --attach-uncovered: the kNN groups, plus every node outside all of them joins the
          group of its nearest centre (padded rows, masked mean). Every node is seen at least once.
`FixedGroupTokenizer` (model.py) pools these precomputed groups with a masked mean; with cover=knn and an
all-true mask it reproduces PhysicsNeMo's own kNN pooling exactly (tests/test_pnm.py).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def node_spacing(pos, k=3):
    """h: each node's mean distance to its k nearest other nodes (src_stab/cfd_data.node_spacing, KD-tree)."""
    d, _ = cKDTree(pos).query(pos, k + 1)
    return d[:, 1:].mean(1)


def fps(pos, m, start=0, scale=None):
    """Deterministic farthest-point sampling (src_stab/cfd_data.fps). With scale (per-node h^2) the distance is
    squared distance / h^2 of the candidate, so refined mesh regions get proportionally more centres."""
    n = pos.shape[0]
    m = min(m, n)
    idx = np.empty(m, np.int64)
    idx[0] = start
    d = np.full(n, np.inf)
    for k in range(1, m):
        d2 = ((pos - pos[idx[k - 1]]) ** 2).sum(-1)
        d = np.minimum(d, d2 if scale is None else d2 / scale)
        idx[k] = int(np.argmax(d))
    return idx


def centres(pos, m, kind="fps"):
    assert kind in ("fps", "spacing"), kind
    return fps(pos, m, scale=node_spacing(pos) ** 2 if kind == "spacing" else None)


def groups(pos, cidx, k, cover="attach"):
    """(M, G) int64 node ids and (M, G) bool mask (False on padding; padding repeats the row's first id)."""
    assert cover in ("knn", "attach"), cover
    _, g = cKDTree(pos).query(pos[cidx], k)
    g = g.astype(np.int64)
    if cover == "knn":
        return g, np.ones(g.shape, bool)
    covered = np.zeros(len(pos), bool)
    covered[np.unique(g)] = True
    unc = np.flatnonzero(~covered)
    _, near = cKDTree(pos[cidx]).query(pos[unc], 1)
    order = np.argsort(near, kind="stable")
    unc, near = unc[order], near[order]
    cnt = np.bincount(near, minlength=len(cidx))
    E = int(cnt.max()) if len(unc) else 0
    out = np.concatenate([g, np.repeat(g[:, :1], E, 1)], 1)
    mask = np.zeros(out.shape, bool)
    mask[:, :k] = True
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    col = k + np.arange(len(unc)) - start[near]
    out[near, col] = unc
    mask[near, col] = True
    return out, mask


def coverage(N, g, mask):
    """Fraction of nodes in at least one group, and the per-node count of groups."""
    c = np.bincount(g[mask], minlength=N)
    return float((c > 0).mean()), c
