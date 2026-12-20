"""Shared by both Datacenter-CFD arms: cached data, grid coordinates, fixed validation points, metrics.

Data: /dev/shm/dc/{train,val}/<case>.npy, float32 (7372800, 7) = [Ux, Uy, Uz, T, p, wallDistance, mask], the
recipe reader's arrays and point order (prepare.py, parity checked value for value). Point n sits at grid
index ix = n % 960, iy = (n // 960) % 96, iz = n // 92160 (checked against the file's own vertices:
x 0..40, y -3.95..0.05, z 0..3.2, spacing 0.0417 / 0.0421 / 0.0405; grid_check.json). This is the same
layout train.py's reshape_fortran produces.
Fields are normalized by the dataset; physical values use the recipe's own constants (inference.py).
"""

import json
import os

import numpy as np
import torch

NX, NY, NZ = 960, 96, 80
NPTS = NX * NY * NZ
CACHE = os.environ.get("DC_CACHE", "/dev/shm/dc")
SPLIT = os.path.join(os.path.dirname(__file__), "split.json")
VAL_POINTS = os.path.join(CACHE, "val_points.npz")
N_VAL_PTS = 262144  # fixed uniform sample of valid points per validation case (both arms)
FIELDS = ["Ux", "Uy", "Uz", "T", "p"]
# examples/cfd/datacenter/inference.py mean_dict / std_dict (U shares one mean/std over its 3 components)
CH_MEAN = np.array([1.5983600616455078] * 3 + [39.0, 6.1226935386657715], dtype=np.float64)
CH_STD = np.array([1.3656059503555298] * 3 + [4.0, 4.166020393371582], dtype=np.float64)
# physical grid (metres) from the files' vertices; isotropic map into about [-1, 1] on x
_LO = np.array([0.0, -3.95, 0.0])
_D = np.array([40.0 / (NX - 1), 4.0 / (NY - 1), 3.2 / (NZ - 1)])
_CEN = np.array([20.0, -1.95, 1.6])
POS_SCALE = 1.0 / (1.05 * 20.0)


def split_names(split):
    sp = json.load(open(SPLIT))
    if "test" in split:
        raise SystemExit("the HF test folder is never used")
    return [n[:-4] for n in sp[split]]


def load(split, name, mmap=True):
    return np.load(f"{CACHE}/{split}/{name}.npy", mmap_mode="r" if mmap else None)


def coords(flat_idx):
    """flat point index (original order) -> isotropic normalized xyz, float32 (n, 3)."""
    n = np.asarray(flat_idx, dtype=np.int64)
    ijk = np.stack([n % NX, (n // NX) % NY, n // (NX * NY)], 1).astype(np.float64)
    return ((_LO + ijk * _D - _CEN) * POS_SCALE).astype(np.float32)


def valid_index(x):
    return np.flatnonzero(np.asarray(x[:, 6]) > 0.5).astype(np.int64)


def val_points():
    """{case: sorted flat indices}, N_VAL_PTS valid points per validation case, drawn once (seed 20261217 + k)."""
    if not os.path.exists(VAL_POINTS):
        out = {}
        for k, name in enumerate(split_names("val")):
            v = valid_index(load("val", name))
            rng = np.random.default_rng(20261217 + k)
            out[name] = np.sort(rng.choice(v, N_VAL_PTS, replace=False)).astype(np.int64)
        tmp = VAL_POINTS + f".tmp{os.getpid()}.npz"
        np.savez(tmp, **out)
        os.replace(tmp, VAL_POINTS)
    z = np.load(VAL_POINTS)
    return {k: z[k] for k in z.files}


@torch.no_grad()
def field_metrics(pred, true):
    """pred, true: (n, 5) normalized [Ux, Uy, Uz, T, p] at valid points -> dict.
    rel L2 per field = sqrt(sum (p - t)^2 / sum t^2) over the points, in physical units (recipe constants)
    and in the dataset's normalized units; U also as one joint 3-vector; mse = mean squared error (normalized)."""
    p, t = pred.double(), true.double()
    out = {"mse_norm": float(((p - t) ** 2).mean())}
    m = torch.as_tensor(CH_MEAN, device=p.device)
    s = torch.as_tensor(CH_STD, device=p.device)
    for space, (a, b) in (("phys", (p * s + m, t * s + m)), ("norm", (p, t))):
        d2, t2 = ((a - b) ** 2).sum(0), (b**2).sum(0)
        for c, f in enumerate(FIELDS):
            out[f"{space}/{f}"] = float((d2[c] / t2[c]).sqrt())
        out[f"{space}/U"] = float((d2[:3].sum() / t2[:3].sum()).sqrt())
    return out


def mean_rows(rows):
    keys = [k for k in rows[0] if k != "case"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def headline(m, prefix=""):
    return {
        k: round(m[prefix + k], 4)
        for k in ("phys/U", "phys/T", "phys/p", "norm/U", "norm/T", "norm/p", "mse_norm")
        if prefix + k in m
    }
