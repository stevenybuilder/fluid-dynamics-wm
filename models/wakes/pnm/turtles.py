"""TurtLES datapipe over the staged files (/content/bench/turtles_stage, read-only).

Staged layout (stager.py there): manifest.jsonl, one line per finished block; train/<case>/b{lo}_{hi}.npy
(100, 131072, 5) float32 in field order p, rho, u, v, w at the nodes np.linspace(0, N-1, 131072).round();
coords_sub.npy (131072, 3); params.json (Re, alpha, a, n). Only the 32 staged TRAINING cases are read: the test
folder is refused unless allow_test=True (frozen design only). split "train" = staged training cases minus VAL_CASES;
split "val" = the staged cases of VAL_CASES (held out by case, read from the train folder).

Per case, built once and cached under <cache>/ (pnm/turtles_geometry.py, read-only, imported):
  wall    exact distance in (x, y) to the body curve (the decoder's SDF channel)
  types   [WALL, CROP, SPAN bits, clipped signed distance to the nominal crop box]; CROP marks nodes the
          stored snapshot keeps past the box x in [-3, 10], |y| <= 3.5 (whole elements kept), i.e. where
          the far field was cut away. No node is masked out of the loss or the metric: the paper scores all
          stored nodes.
  centres token centres (fps | spacing) and node groups (knn | attach), pnm/groups.py
Coordinates and wall distance are scaled by 1/7 around (3.5, 0, pi) so the Fourier features see O(1)
inputs (kNN and the metric are unchanged by a uniform scale). Condition: Re mapped to [-1, 1] over the
sampling range 1000-3900, as TurtLES does (configs/data/turtles.yaml `params: [Re]`;
data/normalization.py `_RE_RANGE = (1000.0, 3900.0)`).
Normalization: norm="official" (the 3-D launch default) reads the benchmark's own train-split statistics,
meta/stats.yaml (320 train cases, all frames and points; what TurtLES z-scores with, configs/data/turtles.yaml:26),
so every run has the same scaling whatever is staged. norm=None computes mean and std over the staged training
cases instead (every 10th frame). Either is saved with the checkpoint. `step_rms` (per-field RMS change between
consecutive saved frames, stats.yaml rms_delta, divided by std) scales the training noise.

Known boundary values (turtles_bc_check.py + turtles_bc_check_reset.py, 12 staged training cases, every staged
frame against frame 0, RMS in units of the official per-field std; interior nodes change by 0.38-1.21):
  WALL u, v, w        0.0026, 0.0035, 0.0008  -> known: no-slip, constant in time (6% of wall nodes move > 1e-3 raw,
                      worst 0.31 std). Reset to the LAST OBSERVED frame: resetting to 0 errs more (0.011, 0.012),
                      since the stored wall value is the solver polynomial on the wall face, not exactly 0.
  WALL p, rho         0.33, 0.29              -> not known (as variable as the interior); never reset.
  CROP_UP (x < -3)    p 0.031, rho 0.025, u-w 0.004-0.009, worst 0.28 -> near-steady but NOT a boundary condition:
                      the inflow (radius 9) lies 6 D further upstream, outside the stored crop; the edge is interior
                      flow that drifts with the body's pressure field. Not reset.
  CROP_SIDE / CROP_DOWN, SPAN  change as much as the interior (wake leaves the crop; periodic planes) -> not known.
So the crop has no inflow or outflow condition at all: every far edge is an open cut through the flow and the model
must predict it from inside the box. `case()["held"]` marks WALL nodes (0.70% of nodes); RESET_CHANNELS are u, v, w.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

STAGE = "/content/bench/turtles_stage"
BENCH_CODE = os.environ.get("PNM_BENCH_CODE", os.path.dirname(os.path.abspath(__file__)))
FIELDS = ("p", "rho", "u", "v", "w")
TEST_DIR = "test_FROZEN_final_only"
POS_SHIFT = np.array([3.5, 0.0, math.pi], np.float32)
POS_SCALE = 7.0
RE_RANGE = (1000.0, 3900.0)
N_TYPES = 4
RESET_CHANNELS = (2, 3, 4)  # u, v, w: constant in time at WALL nodes (turtles_bc_check.py)
# Validation cases, held out by case from the 32 selected training cases (meta/train_selection.json). Rule: one
# or two per shape family (n = 2, 5, 5, 1, inf), Re 1238 / 1557 / 2151 / 2994 / 3749 (family ranks 0, 1, 3, 5, 7
# of 8, i.e. the Re range), angle 2 / 39 / 22 / 27 / 12 deg (the 0-45 range), and later blocks 200_299,
# 100_199, 300_399, 300_399, 200_299, so every window 1-50, 51-150, 151-300, 301-399 is scored on >= 2 cases.
VAL_CASES = (
    "Re1238_alpha2_a1p226_n2",
    "Re1557_alpha39_a0p285_n5",
    "Re2151_alpha22_a0p691_n5",
    "Re2994_alpha27_a0p837_n1",
    "Re3749_alpha12_a1p03_ninf",
)


def _tg():
    if BENCH_CODE not in sys.path:
        sys.path.append(BENCH_CODE)
    import turtles_geometry

    return turtles_geometry


def official_norm(root=STAGE):
    import yaml

    st = yaml.safe_load(open(os.path.join(root, "meta", "stats.yaml")))
    mean = [float(st["mean"][f]) for f in FIELDS]
    std = [float(st["std"][f]) for f in FIELDS]
    return {
        "mean": mean,
        "std": std,
        "fields": list(FIELDS),
        "source": "meta/stats.yaml (official, 320 train cases)",
        "step_rms": [float(st["rms_delta"][f]) / s_ for f, s_ in zip(FIELDS, std)],
    }


def manifest(root=STAGE, split="train", allow_test=False):
    if split not in ("train", "val") and not allow_test:
        raise PermissionError("TurtLES test cases stay closed until a design is frozen (allow_test=False)")
    by_case = {}
    for line in open(os.path.join(root, "manifest.jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("split") == ("train" if split == "val" else split) and r.get("status") == "ok":
            by_case.setdefault(r["case"], []).append(r["block"])
    return {c: sorted(b, key=lambda x: int(x.split("_")[0])) for c, b in sorted(by_case.items())}


def runs(blocks):
    """Contiguous frame runs [(start, end_exclusive)] from block names like '0_99'."""
    out = []
    for lo, hi in sorted(tuple(int(x) for x in b.split("_")) for b in blocks):
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi + 1)
        else:
            out.append((lo, hi + 1))
    return out


class TurtLES:
    def __init__(
        self,
        root=STAGE,
        split="train",
        tokens=1024,
        knn_pool=32,
        cover="attach",
        centres="fps",
        device="cpu",
        norm=None,
        n_cases=None,
        cases=None,
        cache="/content/pnm/cache/turtles",
        allow_test=False,
        val=VAL_CASES,
    ):
        self.root, self.split, self.device = root, split, device
        self.tokens, self.k, self.cover, self.centre_kind, self.cache_dir = (
            tokens,
            knn_pool,
            cover,
            centres,
            cache,
        )
        self.blocks = manifest(root, split, allow_test)
        val = tuple(val or ())
        if split == "train":
            ids = [c for c in self.blocks if c not in val]
        elif split == "val":
            ids = [c for c in val if c in self.blocks]
        else:
            ids = list(self.blocks)
        if cases is not None:
            ids = [c for c in cases if c in ids]
        self.ids = ids[:n_cases] if n_cases else ids
        self.dir = os.path.join(root, TEST_DIR if split == "test" else "train")
        self.runs = {c: runs(self.blocks[c]) for c in self.ids}
        os.makedirs(cache, exist_ok=True)
        self.norm = official_norm(root) if norm == "official" else (norm or self._stats())
        self.mean = np.float32(self.norm["mean"])
        self.std = np.float32(self.norm["std"])
        self.static = {}

    def __len__(self):
        return len(self.ids)

    def _stats(self, every=10):
        """Mean and std per field over the staged training cases, every 10th frame, all kept nodes (float64)."""
        assert self.split == "train", "normalization comes from training cases only"  # val cases excluded
        s1, s2, n = np.zeros(5), np.zeros(5), 0
        for c in self.ids:
            for b in self.blocks[c]:
                a = np.load(os.path.join(self.dir, c, f"b{b}.npy"), mmap_mode="r")[::every].astype(np.float64)
                s1 += a.sum((0, 1))
                s2 += (a * a).sum((0, 1))
                n += a.shape[0] * a.shape[1]
        mean = s1 / n
        return {
            "mean": mean.tolist(),
            "std": np.sqrt(s2 / n - mean**2).tolist(),
            "fields": list(FIELDS),
            "cases": list(self.ids),
            "frames_every": every,
            "source": "staged training cases",
        }

    def geometry(self, c):
        """Cached per-case static arrays (numpy)."""
        p = os.path.join(self.cache_dir, f"{c}_m{self.tokens}_k{self.k}_{self.centre_kind}_{self.cover}.npz")
        if os.path.exists(p):
            return dict(np.load(p))
        tg = _tg()
        prm = json.load(open(os.path.join(self.dir, c, "params.json")))
        xyz = np.load(os.path.join(self.dir, c, "coords_sub.npy")).astype(np.float64)
        d = tg.wall_distance(xyz, prm["a"], float(prm["n"]), prm["alpha"], workers=8)
        bits = tg.node_type(xyz, d)
        bd = tg.box_distance(xyz)
        from pnm.groups import centres as mk_centres, groups as mk_groups

        pos = ((xyz - POS_SHIFT) / POS_SCALE).astype(np.float32)
        ci = mk_centres(pos.astype(np.float64), self.tokens, self.centre_kind)
        g, m = mk_groups(pos.astype(np.float64), ci, self.k, self.cover)
        out = {
            "pos": pos,
            "wall": (d / POS_SCALE).astype(np.float32),
            "bits": bits,
            "box": bd.astype(np.float32),
            "centre_idx": ci,
            "groups": g,
            "gmask": m,
            "Re": np.float32(prm["Re"]),
        }
        np.savez(p + ".tmp.npz", **out)
        os.replace(p + ".tmp.npz", p)
        return out

    def case(self, i):
        if i not in self.static:
            g = self.geometry(self.ids[i])
            t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)  # noqa: E731
            b = g["bits"]
            types = np.stack([(b & 1) > 0, (b & 2) > 0, (b & 8) > 0, np.clip(g["box"], -1.0, 1.0)], -1)
            m = g["gmask"]
            self.static[i] = {
                "pos": t(g["pos"]),
                "types": t(types),
                "wall": t(g["wall"][:, None]),
                "centres": t(g["pos"][g["centre_idx"]]),
                "N": len(g["pos"]),
                "groups": (torch.as_tensor(g["groups"], device=self.device), t(m / m.sum(1, keepdims=True))),
                "cond": t([2 * (float(g["Re"]) - RE_RANGE[0]) / (RE_RANGE[1] - RE_RANGE[0]) - 1]),
                "bits": b,
                "held": torch.as_tensor((b & 1) > 0, device=self.device),
            }
        return self.static[i]

    def frames(self, i):
        """Sorted staged frame numbers of case i."""
        return [f for s, e in self.runs[self.ids[i]] for f in range(s, e)]

    def raw(self, i, frames):
        """Physical-unit frames (len(frames), N, 5) of case i; frames must lie in staged blocks."""
        c, out = self.ids[i], []
        for f in frames:
            b = next(b for b in self.blocks[c] if int(b.split("_")[0]) <= f <= int(b.split("_")[1]))
            out.append(
                np.load(os.path.join(self.dir, c, f"b{b}.npy"), mmap_mode="r")[f - int(b.split("_")[0])]
            )
        return np.stack(out)

    def fields(self, i, t0, L, push=0, h=1):
        idx = (
            list(range(t0, t0 + L))
            if push == 0
            else list(range(t0, t0 + h)) + list(range(t0 + h + push, t0 + push + L))
        )
        return torch.as_tensor((self.raw(i, idx) - self.mean) / self.std, device=self.device)

    def starts(self, i, span):
        """Valid window starts of case i for a window covering `span` consecutive frames."""
        return [t for s, e in self.runs[self.ids[i]] for t in range(s, e - span + 1)]

    def batch(self, items, Q, rng, push=0, h=1, keep=None):
        cases = [self.case(i) for i, _, _ in items]
        q_idx = [
            torch.as_tensor(rng.choice(s["N"], size=Q, replace=s["N"] < Q), device=self.device) for s in cases
        ]
        if keep is not None:
            items, cases, q_idx = items[keep], cases[keep], q_idx[keep]
        return {
            "cases": cases,
            "fields": [self.fields(i, t0, L, push, h) for i, t0, L in items],
            "q_idx": q_idx,
            "q": torch.stack([s["pos"][q] for s, q in zip(cases, q_idx)]),
            "q_wall": torch.stack([s["wall"][q] for s, q in zip(cases, q_idx)]),
            "centres": torch.stack([s["centres"] for s in cases]),
            "cond": torch.stack([s["cond"] for s in cases]),
        }

    def sample(self, seed, step, B, L, Q, cases=None, push=0, h=1, rank=0, world=1):
        """Pure function of (seed, step); global batch B*world, rank r takes [rB, (r+1)B)."""
        rng = np.random.default_rng([seed, step])
        G = B * world
        pool = np.arange(len(self)) if cases is None else np.asarray(cases)
        cs = pool[rng.integers(0, len(pool), size=G)]
        items = []
        for c in cs:
            st = self.starts(int(c), L + push)
            items.append((int(c), int(st[rng.integers(0, len(st))]), L))
        return self.batch(items, Q, rng, push, h, None if world == 1 else slice(rank * B, (rank + 1) * B))
