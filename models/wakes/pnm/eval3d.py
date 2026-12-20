"""Mean-flow reference for wake skill measurements."""

import json
import math
import os

import numpy as np

from pnm.turtles import POS_SCALE, POS_SHIFT, STAGE


def inside_body(xy, a, n, alpha_deg, b=0.5):
    """Super-ellipse |x/a|^n + |y/b|^n < 1 rotated by alpha (bench/turtles_geometry.body_curve's frame)."""
    t = math.radians(alpha_deg)
    x, y = xy[:, 0] * math.cos(t) + xy[:, 1] * math.sin(t), -xy[:, 0] * math.sin(t) + xy[:, 1] * math.cos(t)
    if math.isinf(n):
        return (np.abs(x) < a) & (np.abs(y) < b)
    return np.abs(x / a) ** n + np.abs(y / b) ** n < 1.0


def time_mean(d, i, cache):
    p = os.path.join(cache, f"{d.ids[i]}_tmean.npy")
    if not os.path.exists(p):
        acc = np.zeros((d.case(i)["N"], 5))
        fr = d.frames(i)
        for a in range(0, len(fr), 25):
            acc += d.raw(i, fr[a : a + 25]).astype(np.float64).sum(0)
        np.save(p + ".tmp.npy", (acc / len(fr)).astype(np.float32))
        os.replace(p + ".tmp.npy", p)
    return np.load(p)


def climatology(dv, i, dt, cache, k=8, tol=0.3):
    from scipy.spatial import cKDTree

    gv = dv.geometry(dv.ids[i])
    xy = (gv["pos"].astype(np.float64) * POS_SCALE + POS_SHIFT)[:, :2]
    acc, cnt = np.zeros((len(xy), 5)), np.zeros(len(xy))
    for j, c in enumerate(dt.ids):
        g = dt.geometry(c)
        prm = json.load(open(os.path.join(dt.dir, c, "params.json")))
        xyc = (g["pos"].astype(np.float64) * POS_SCALE + POS_SHIFT)[:, :2]
        dist, nn = cKDTree(xyc).query(xy, k, workers=8)
        ok = (dist[:, 0] < tol) & ~inside_body(xy, prm["a"], float(prm["n"]), prm["alpha"])
        acc[ok] += time_mean(dt, j, cache)[nn[ok]].mean(1)
        cnt[ok] += 1
    pred = np.where(
        cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], np.asarray(dv.mean, np.float64)[None]
    )
    return pred, float((cnt == 0).mean()), int(len(dt.ids))
