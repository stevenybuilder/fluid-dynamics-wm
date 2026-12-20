"""Late-horizon skill scores against the model-free time-mean field (review of Dec 18, 4:10 AM).

A rollout that stays bounded can do so by collapsing to a mean state. Per scored frame this adds:
  acc        anomaly correlation: cos angle between (pred - clim) and (truth - clim), mean over the 5 channels
  amp_ratio  |pred - clim| / |truth - clim|, mean over channels (below 1 = shrinking toward the time mean)
  blend      VRMSE of 0.5 * (first frame + clim), a no-model reference
clim is pnm.eval3d.climatology (time mean of nearby training wings), the same field as the climatology baseline.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from pnm.evaluate import frame_errors

ROOT = os.environ.get("TURTLES_ROOT", "")
CACHE = os.environ.get("TURTLES_CACHE", "/content/pnm/cache/turtles")


def clim_field(dv, i, dev):
    p = os.path.join(CACHE, f"{dv.ids[i]}_climval.npy")
    if not os.path.exists(p):
        from pnm import eval3d
        from pnm.turtles import TurtLES

        dt = TurtLES(
            ROOT or eval3d.STAGE,
            "train",
            tokens=1024,
            knn_pool=32,
            cover="attach",
            centres="spacing",
            norm="official",
            cache=CACHE,
        )
        f = eval3d.climatology(dv, i, dt, CACHE)[0].astype(np.float32)
        np.save(p + ".tmp.npy", f)
        os.replace(p + ".tmp.npy", p)
    return torch.as_tensor(np.load(p), device=dev)


def skill(pred, tg, clim, first):
    pa, ta = (pred - clim).double(), (tg - clim).double()
    na, nt = torch.linalg.vector_norm(pa, dim=0), torch.linalg.vector_norm(ta, dim=0)
    acc = (pa * ta).sum(0) / (na * nt + 1e-12)
    return (
        float(acc.mean()),
        float((na / (nt + 1e-12)).mean()),
        float(frame_errors(0.5 * (first + clim), tg)[1].mean()),
    )
