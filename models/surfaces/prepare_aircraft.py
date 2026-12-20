"""Stage a HiLiftAeroML surface subset from the public processed release (ayz2/hiliftaeroml_processed, CC-BY-SA-4.0)
straight onto the box: N_TRAIN seeded training samples + every validation sample, each thinned to at most POINTS random
rows (seeded per stem). Columns kept: x y z cp cf_x cf_y cf_z (float32). No login, no token. Resumable.
  python prepare_aircraft.py --out /content/hilift/data --n-train 400 --points 1000000 --workers 16"""

import argparse, json, os, random, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE = "https://huggingface.co/datasets/ayz2/hiliftaeroml_processed/resolve/main/collated"


def fetch(url, dst):
    tmp = dst + ".part"
    for attempt in range(5):
        rc = subprocess.call(["curl", "-sSL", "--fail", "--retry", "3", "-m", "1800", "-o", tmp, url])
        if rc == 0:
            os.replace(tmp, dst)
            return
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def one(stem, a):
    dst = f"{a.out}/samples/{stem}.npy"
    if os.path.exists(dst):
        return stem, -1, -1
    raw = f"{a.out}/raw/{stem}.npy"
    fetch(f"{BASE}/samples/{stem}.npy", raw)
    x = np.load(raw, mmap_mode="r")
    n = x.shape[0]
    assert x.ndim == 2 and x.shape[1] == 7, x.shape
    if n > a.points:
        idx = np.sort(np.random.default_rng(zlib.crc32(stem.encode())).choice(n, a.points, replace=False))
        y = np.asarray(x[idx], dtype=np.float32)
    else:
        y = np.asarray(x, dtype=np.float32)
    assert np.isfinite(y).all(), stem
    np.save(dst + ".tmp.npy", y)
    os.replace(dst + ".tmp.npy", dst)
    del x
    os.remove(raw)
    return stem, n, y.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--points", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for d in ("samples", "raw", "meta"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    for f in (
        "manifest.json",
        "splits/train.json",
        "splits/val.json",
        "norm_stats.npz",
        "norm_stats_centered.npz",
        "norm_stats_centered_thinned.npz",
        "metadata.npz",
    ):
        dst = f"{a.out}/meta/{f.replace('/', '_')}"
        if not os.path.exists(dst):
            fetch(f"{BASE}/{f}", dst)
    tr = json.load(open(f"{a.out}/meta/splits_train.json"))
    va = json.load(open(f"{a.out}/meta/splits_val.json"))
    assert not set(tr) & set(va), "train / val stems overlap"
    geo = lambda s: s.split("_AoA_")[0]
    print(
        "release: train",
        len(tr),
        "val",
        len(va),
        "| geometries train",
        len({geo(s) for s in tr}),
        "val",
        len({geo(s) for s in va}),
        "shared geometries",
        len({geo(s) for s in tr} & {geo(s) for s in va}),
        flush=True,
    )
    sub = sorted(random.Random(0).sample(sorted(tr), min(a.n_train, len(tr))))
    json.dump(
        dict(
            train=sub,
            val=sorted(va),
            points=a.points,
            source="ayz2/hiliftaeroml_processed (collated surface)",
            columns=["x", "y", "z", "cp", "cf_x", "cf_y", "cf_z"],
        ),
        open(f"{a.out}/subset.json", "w"),
        indent=1,
    )
    todo = sorted(va) + sub  # validation first: runs can start scoring before the training subset is complete
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for stem, n, k in ex.map(lambda s: one(s, a), todo):
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} {stem} rows {n} -> {k} | {time.time() - t0:.0f}s", flush=True)
    open(f"{a.out}/STAGED", "w").write(time.strftime("%F %T"))
    print("STAGED", len(todo), flush=True)


if __name__ == "__main__":
    main()
