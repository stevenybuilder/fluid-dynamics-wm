"""Row 422 (latent at mesh points): per room, M seeded random valid mesh points and, for every grid point, its K = 8 nearest of them.
  python ptlat_tables.py <M> <workers>   ->  /dev/shm/row422/pt<M>/<split>/<case>_{ref,nn}.npy   (ref int64 [M]; nn uint16 bits in int16 [N, 8])
The subset depends on the room name and M only (not on the training seed), so it is the same at train and validation time.
Distances are in physical metres (dc_common.coords). `check`: temperature of one TRAINING room read back from M points, p = 1 and 2."""

import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

import dc_common as D  # noqa: E402

K = 8
ROOT = "/dev/shm/row422"


def one(j):
    split, name, M = j
    out = f"{ROOT}/pt{M}/{split}/{name}"
    if os.path.exists(out + "_nn.npy"):
        return name
    v = D.valid_index(D.load(split, name))
    rng = np.random.default_rng([422, M, zlib.crc32(name.encode())])
    ref = np.sort(rng.choice(v, M, replace=False)).astype(np.int64)
    _, nn = cKDTree(D.coords(ref)).query(D.coords(np.arange(D.NPTS)), k=K, workers=1)
    np.save(out + "_ref.npy", ref)
    np.save(out + ".tmp.npy", nn.astype(np.uint16).view(np.int16))
    os.replace(out + ".tmp.npy", out + "_nn.npy")
    return name


if __name__ == "__main__":
    M, t = int(sys.argv[1]), time.time()
    assert M <= 65536
    jobs = [(s, n, M) for s in ("val", "train") for n in D.split_names(s)]
    for s in ("val", "train"):
        os.makedirs(f"{ROOT}/pt{M}/{s}", exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for _ in ex.map(one, jobs):
            pass
    n = D.split_names("train")[0]
    x = np.asarray(D.load("train", n))
    v = D.valid_index(x)[::16]
    ref = np.load(f"{ROOT}/pt{M}/train/{n}_ref.npy")
    nn = np.load(f"{ROOT}/pt{M}/train/{n}_nn.npy")[v].view(np.uint16).astype(np.int64)
    d2 = ((D.coords(v)[:, None] - D.coords(ref)[nn]) ** 2).sum(-1)
    mae = {}
    for p in (1, 2):
        w = 1 / np.maximum(d2, 1e-10) ** (p / 2)
        w /= w.sum(1, keepdims=True)
        mae[p] = round(float(np.abs((w * x[ref[nn], 3]).sum(1) - x[v, 3]).mean() * D.CH_STD[3]), 4)
    print(
        f"TABLES_DONE M={M} rooms={len(jobs)} {time.time() - t:.0f}s | {n}: true T read back by IDW, MAE C: p=1 {mae[1]}, p=2 {mae[2]}; "
        f"nearest-point distance median {float(np.median(np.sqrt(d2.min(1)))) / D.POS_SCALE:.3f} m",
        flush=True,
    )
