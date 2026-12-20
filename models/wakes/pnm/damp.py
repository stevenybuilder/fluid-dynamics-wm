"""Leave-one-out climatology for training wakes."""

import json
import os

import numpy as np
import torch

from pnm.skill import CACHE


def clim_field_loo(dt, i, dev, k=8, tol=0.3):
    """pnm.eval3d.climatology for a training case, with that case left out."""
    p = os.path.join(CACHE, f"{dt.ids[i]}_climloo.npy")
    if not os.path.exists(p):
        from scipy.spatial import cKDTree

        from pnm.eval3d import POS_SCALE, POS_SHIFT, inside_body, time_mean

        gv = dt.geometry(dt.ids[i])
        xy = (gv["pos"].astype(np.float64) * POS_SCALE + POS_SHIFT)[:, :2]
        acc, cnt = np.zeros((len(xy), 5)), np.zeros(len(xy))
        for j, c in enumerate(dt.ids):
            if j == i:
                continue
            g = dt.geometry(c)
            prm = json.load(open(os.path.join(dt.dir, c, "params.json")))
            xyc = (g["pos"].astype(np.float64) * POS_SCALE + POS_SHIFT)[:, :2]
            dist, nn = cKDTree(xyc).query(xy, k, workers=8)
            ok = (dist[:, 0] < tol) & ~inside_body(xy, prm["a"], float(prm["n"]), prm["alpha"])
            acc[ok] += time_mean(dt, j, CACHE)[nn[ok]].mean(1)
            cnt[ok] += 1
        f = np.where(
            cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], np.asarray(dt.mean, np.float64)[None]
        ).astype(np.float32)
        np.save(p + ".tmp.npy", f)
        os.replace(p + ".tmp.npy", p)
    return torch.as_tensor(np.load(p), device=dev)
