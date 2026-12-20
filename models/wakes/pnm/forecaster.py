"""Autoregressive latent-grid forecaster for TurtLES.

Use --init-from and --freeze-encdec 1 to train only the predictor.

  frame -> density-following lattice (cell means) -> 3D conv encoder -> z (c numbers per latent cell)
  z_t, static geometry lattice, Reynolds number -> residual 3D conv predictor -> z_{t+1}
  z, query position -> trilinear read + Fourier features -> MLP -> p, rho, u, v, w   (cost independent of mesh size)

Training follows the token forecaster's recipe (pnm/train_step.py) wherever it applies: one context frame, unrolled
K = 1 -> 4 over the first 40% of steps with gradients through the chain, field noise of one step's RMS on the input
frame before encoding (targets clean), losses = decode(predicted latents) + decode(true latents) + latent loss
(0.5 MSE + 0.5 (1 - cos), full gradient to the target) + SIGReg on the target latents; --objective recon drops the
last two. Same cases, frames, normalisation, sampler and scorer as the token runs and pnm/transolver.py.

  train: python -m pnm.forecaster train --out RUN [--objective jepa|recon]
  eval:  python -m pnm.forecaster eval  --out RUN   -> RUN/eval_latent.jsonl (+ floor and one-step references)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pnm  # noqa: F401
from pnm.evaluate import T_TOTAL, WINDOWS, aggregate, frame_errors, summarize_record, window_mean
from pnm.train_step import recon_loss
from pnm.turtles import TurtLES

REF = "/content/run/results/turtles3d/noise_jepa_s0_8000/ckpt.pt"
CASES = "/content/run/results/turtles3d/pair_cases.json"
DEV = os.environ.get("LG_DEVICE", "cuda")  # cpu only for a code smoke test
NF = 8  # Fourier frequencies per axis
TAU = (
    2.0,
    5.0,
    12.0,
)  # --ctx 1: lead-time features exp(-lead / tau); they fade to zero, so long leads look alike
CARRY = (5.0, 20.0, float("inf"))  # evaluation only: fade lengths (steps) for the context-frame detail carry


def warp_axis(p, w, K=257):
    """Monotone map of one coordinate to [-1, 1]: w * (quantile position) + (1 - w) * (linear position)."""
    lin = 2 * (p - p.min()) / (p.max() - p.min()) - 1
    if w == 0:
        return lin
    knots = torch.quantile(
        p[torch.randperm(len(p), generator=torch.Generator().manual_seed(0))[:65536]].cpu().double(),
        torch.linspace(0, 1, K, dtype=torch.float64),
    ).to(p.device)
    knots = knots + torch.arange(K, device=p.device, dtype=torch.float64) * 1e-9  # strictly increasing
    i = torch.searchsorted(knots, p.double().contiguous()).clamp(1, K - 1)
    t = ((p.double() - knots[i - 1]) / (knots[i] - knots[i - 1])).clamp(0, 1)
    q = (2 * (i - 1 + t) / (K - 1) - 1).float()
    return w * q + (1 - w) * lin


def static(s, G, warp):
    """Per-case lattice coordinates u (N, 3) in [-1, 1], flat cell index per node, per-cell node count, and the
    static lattice (3, GZ, GY, GX): cell-mean wall distance, log node count, Reynolds number."""
    if "lg" not in s:
        GX, GY, GZ = G
        pos = s["pos"]
        u = torch.stack(
            [warp_axis(pos[:, 0], warp), warp_axis(pos[:, 1], warp), warp_axis(pos[:, 2], 0.0)], -1
        )
        ij = [((u[:, k] + 1) / 2 * g).long().clamp(0, g - 1) for k, g in enumerate(G)]
        cell = (ij[2] * GY + ij[1]) * GX + ij[0]
        cnt = torch.zeros(GX * GY * GZ, device=pos.device).index_add_(
            0, cell, torch.ones(len(cell), device=pos.device)
        )
        wall = (
            torch.zeros(GX * GY * GZ, 1, device=pos.device).index_add_(0, cell, s["wall"].float())
            / cnt.clamp(min=1)[:, None]
        )
        occ = torch.log1p(cnt)[:, None] / 3.0
        re = s["cond"].expand(len(occ), 1) * (cnt > 0)[:, None]
        s["lg"] = {
            "u": u,
            "cell": cell,
            "cnt": cnt,
            "geo": torch.cat([wall, occ, re], -1).T.reshape(3, GZ, GY, GX),
        }
    return s["lg"]


def rasterize(f, s, G, warp):
    """f (T, N, 5) normalised fields -> (T, 8, GZ, GY, GX): cell means of the 5 fields + the static lattice."""
    lg = static(s, G, warp)
    GX, GY, GZ = G
    T = f.shape[0]
    g = (
        torch.zeros(T, GX * GY * GZ, 5, device=f.device).index_add_(1, lg["cell"], f.float())
        / lg["cnt"].clamp(min=1)[None, :, None]
    )
    g = g.transpose(1, 2).reshape(T, 5, GZ, GY, GX)
    return torch.cat([g, lg["geo"][None].expand(T, -1, -1, -1, -1)], 1)


class Res(nn.Module):
    def __init__(self, c, dil=(1, 1, 1)):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1 = nn.Conv3d(c, c, 3, padding=dil, dilation=dil)
        self.c2 = nn.Conv3d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(x))))))


def down(cin, stride, width):
    """Conv stem + two residual blocks per level, halving the lattice log2(stride) times. Returns (layers, width)."""
    layers, w = [nn.Conv3d(cin, width, 3, padding=1), Res(width), Res(width)], width
    for _ in range(int(math.log2(stride))):
        layers += [
            nn.Conv3d(w, min(2 * w, 256), 3, stride=2, padding=1),
            Res(min(2 * w, 256)),
            Res(min(2 * w, 256)),
        ]
        w = min(2 * w, 256)
    return layers, w


class LatGridWM(nn.Module):
    """Encoder and decoder are pnm/ae_latgrid.py's LatGridAE (same layer layout); the predictor is new."""

    def __init__(self, a):
        super().__init__()
        assert a.stride in (1, 2, 4, 8)
        layers, w = down(8, a.stride, a.width)
        self.enc = nn.Sequential(*layers, nn.GroupNorm(8, w), nn.GELU(), nn.Conv3d(w, a.c, 1))
        self.ctx = int(
            getattr(a, "ctx", 0)
        )  # decoder also reads the observed frame's values at the query and the lead time
        d_in = a.c + 3 * 2 * NF + 3 + 3 + 1 + 4 + 1 + ((5 + len(TAU)) if self.ctx else 0)
        dw = a.dec_width
        self.dec = nn.Sequential(
            nn.Linear(d_in, dw),
            nn.GELU(),
            nn.Linear(dw, dw),
            nn.GELU(),
            nn.Linear(dw, dw),
            nn.GELU(),
            nn.Linear(dw, dw),
            nn.GELU(),
            nn.Linear(dw, 5),
        )
        self.register_buffer("freq", (2.0 ** torch.arange(NF)) * math.pi)
        if self.ctx:
            self.register_buffer("tau", torch.tensor(TAU))
            self.skip = nn.Linear(len(TAU), 5)  # direct path: lead-dependent share of the observed value
            nn.init.zeros_(self.skip.weight)
            nn.init.zeros_(self.skip.bias)  # noqa: E702
        # predictor: static geometry lattice reduced to the latent resolution, then dilated residual blocks
        gl, gw = down(3, a.stride, 16)
        self.geo = nn.Sequential(*gl, nn.GroupNorm(8, gw), nn.GELU(), nn.Conv3d(gw, a.geo_c, 1))
        pw = a.pred_width
        dils = [(1, 1, 1), (1, 2, 2), (2, 4, 4)] * (a.pred_blocks // 3) + [(1, 1, 1)] * (a.pred_blocks % 3)
        self.obs_cond = bool(
            getattr(a, "obs_cond", 0)
        )  # the observed frame's lattice is a predictor input at every step
        self.pin = nn.Conv3d(a.c + a.geo_c + (a.c if self.obs_cond else 0), pw, 3, padding=1)
        self.pblocks = nn.Sequential(*[Res(pw, d) for d in dils])
        self.pout = nn.Sequential(nn.GroupNorm(8, pw), nn.GELU(), nn.Conv3d(pw, a.c, 1))
        nn.init.zeros_(self.pout[-1].weight)
        nn.init.zeros_(self.pout[-1].bias)  # starts as "copy the last latent"

    def encode(self, grids):  # (B, 8, GZ, GY, GX) -> (B, c, GZ/s, GY/s, GX/s)
        return self.enc(grids)

    def geometry(self, geo):  # (B, 3, GZ, GY, GX) -> (B, geo_c, latent lattice)
        return self.geo(geo)

    def step(self, z, g, z0=None):
        x = [z, g] + ([z0.to(z.dtype)] if self.obs_cond else [])
        return z + self.pout(self.pblocks(self.pin(torch.cat(x, 1))))

    def decode(self, z, u, pos, wall, types, cond, x0=None, lead=None):
        """z (B, c, ...), u and pos (B, Q, 3), wall (B, Q, 1), types (B, Q, 4), cond (B, 1) -> (B, Q, 5).
        --ctx 1: x0 (B, Q, 5) normalised observed-frame values at the queries, lead (B,) steps since that frame."""
        lat = F.grid_sample(
            z.float(), u[:, :, None, None, :], mode="bilinear", padding_mode="border", align_corners=False
        )
        lat = lat[:, :, :, 0, 0].transpose(1, 2)
        ang = pos[..., None] * self.freq
        ff = torch.cat([ang.sin(), ang.cos()], -1).flatten(2)
        h = [lat, ff, pos, u, wall, types, cond[:, None, :].expand(-1, u.shape[1], -1)]
        if not self.ctx:
            return self.dec(torch.cat(h, -1))
        lf = torch.exp(-lead.float()[:, None] / self.tau)[:, None, :].expand(
            -1, u.shape[1], -1
        )  # (B, Q, len(TAU))
        x0 = x0.float()
        return self.dec(torch.cat(h + [x0, lf], -1)) + self.skip(lf) * x0


def data(a, split, dev):
    from omegaconf import OmegaConf

    ck = torch.load(a.ref, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["cfg"])
    d = cfg.data
    cases = json.load(open(a.cases))["cases"] if split == "train" else None
    kw = dict(cases=cases) if split == "train" else {}
    ds = TurtLES(
        d.turtles_root,
        split,
        cfg.model.tokens,
        cfg.model.knn_pool,
        d.cover,
        d.centres,
        dev,
        ck["norm"],
        *((d.train_cases,) if split == "train" else ()),
        cache=d.cache,
        **kw,
    )
    if cases is not None and list(ds.ids) != list(cases):
        raise RuntimeError("training cases differ from the pinned list")
    return ds


def amp(dev, on=True):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on and dev == "cuda")


PRED = ("pin.", "pblocks.", "pout.")  # the predictor proper; `geo` only feeds `step`


def load_frozen(model, a, dev):
    """Copies everything but the predictor from a.init_from into model and freezes it. Returns {name: frozen tensor copy}."""
    src = torch.load(a.init_from, map_location=dev, weights_only=False)
    for k in (
        "grid",
        "stride",
        "c",
        "warp",
        "width",
        "dec_width",
        "geo_c",
        "pred_width",
        "pred_blocks",
        "ctx",
        "obs_cond",
        "seed",
    ):
        if src["args"].get(k, getattr(a, k)) != getattr(a, k):
            raise RuntimeError(
                f"--init-from was trained with {k}={src['args'][k]}, this run has {getattr(a, k)}"
            )
    fresh = tuple(PRED) + (() if a.freeze_geo else ("geo.",))
    keep = {k: v for k, v in src["model"].items() if not k.startswith(fresh)}
    miss = model.load_state_dict(keep, strict=False)
    assert not miss.unexpected_keys and all(k.startswith(fresh) for k in miss.missing_keys), miss
    for k, p in model.named_parameters():
        p.requires_grad_(k.startswith(fresh))
    return {k: v.clone() for k, v in keep.items()}


@torch.no_grad()
def latent_stats(model, ds, a, G, dev, n=8):
    """Per-channel mean and std over all latent cells of n evenly spaced clean frames of every training wake."""
    s1 = s2 = cnt = 0.0
    for i in range(len(ds.ids)):
        fr = ds.frames(i)
        for k in sorted({int(fr[int(round(x))]) for x in np.linspace(0, len(fr) - 1, n)}):
            with amp(dev):
                z = model.encode(rasterize(ds.fields(i, k, 1).float(), ds.case(i), G, a.warp))
            z = z.double().transpose(0, 1).flatten(1)
            s1, s2, cnt = s1 + z.sum(1), s2 + z.square().sum(1), cnt + z.shape[1]
    m = s1 / cnt
    return m.float(), (s2 / cnt - m * m).clamp_min(1e-12).sqrt().float()


def train(a):
    from src.losses.builders import compute_latent_loss
    from src.losses.sigreg import TokenLatentSIGReg

    dev = DEV
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    G = tuple(int(x) for x in a.grid.split(","))
    model = LatGridWM(a).to(dev)
    sigreg = TokenLatentSIGReg(knots=17, num_proj=1024).to(dev)
    frozen = load_frozen(model, a, dev) if a.freeze_encdec else {}
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=1e-3, betas=(0.9, 0.95))
    warm = max(1, int(0.02 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))
    )
    ck, step = os.path.join(a.out, "ckpt.pt"), 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])  # noqa: E702
        step = s["step"]
    ds = data(a, "train", dev)
    lat_cells = (G[0] // a.stride) * (G[1] // a.stride) * (G[2] // a.stride)
    json.dump(
        {
            "cases": list(ds.ids),
            "args": vars(a),
            "params": sum(p.numel() for p in ps),
            "latent_numbers": a.c * lat_cells,
        },
        open(os.path.join(a.out, "train_cases.json"), "w"),
        indent=1,
    )
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    lm = ls = None
    if a.freeze_encdec:
        lm, ls = latent_stats(model, ds, a, G, dev)  # no random numbers drawn; same values after a resume
        names = [
            k
            for k, p in model.named_parameters()
            if any(p is q for g in opt.param_groups for q in g["params"])
        ]
        json.dump(
            {
                "init_from": a.init_from,
                "lat_mean": lm.tolist(),
                "lat_std": ls.tolist(),
                "lat_std_used": bool(a.lat_std),
                "optimised": names,
                "optimised_numbers": sum(p.numel() for p in ps),
                "frozen": sorted(frozen),
            },
            open(os.path.join(a.out, "frozen.json"), "w"),
            indent=1,
        )
    jepa, t_start = a.objective == "jepa", time.time()
    step_rms = torch.as_tensor(
        ds.norm["step_rms"], device=dev, dtype=torch.float32
    )  # per-field RMS one-step change
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    if a.freeze_encdec:  # GroupNorm only, so this changes nothing; kept explicit
        model.enc.eval()
        model.dec.eval()
        model.geo.train(not a.freeze_geo)  # noqa: E702
    while step < a.steps:
        t0 = time.time()
        K = int(round(a.k_start + (a.k_max - a.k_start) * min(1.0, step / max(1.0, a.k_ramp_frac * a.steps))))
        J = int(np.random.default_rng([a.seed, step, 7]).integers(0, a.pre_max + 1)) if a.pre_max > 0 else 0
        b = ds.sample(a.seed, step, a.batch, 1 + K + J, a.queries, h=1)
        if (
            J
        ):  # keep the context frame and the K frames after a J-step gap; the gap is rolled without gradient
            b["fields"] = [x[[0] + list(range(J + 1, J + K + 1))] for x in b["fields"]]
        cs, qi = b["cases"], b["q_idx"]
        B = len(cs)
        g = torch.Generator(device=dev).manual_seed(a.seed * 1000003 + step)
        grids, noisy = [], []
        for f, s in zip(b["fields"], cs):  # f (1+K, N, 5)
            f = f.float()
            grids.append(rasterize(f, s, G, a.warp))
            e = (
                a.noise_std * step_rms * torch.randn(f[:1].shape, generator=g, device=dev)
            )  # recipe: pnm/train_step.field_noise
            if s.get("held") is not None:  # wall nodes keep their known velocity
                e[:, s["held"], 2:5] = 0.0
            noisy.append(rasterize(f[:1] + e, s, G, a.warp)[0])
        grids = torch.stack(grids)  # (B, 1+K, 8, GZ, GY, GX)
        u = torch.stack([static(s, G, a.warp)["u"][q] for s, q in zip(cs, qi)])
        types = torch.stack([s["types"][q] for s, q in zip(cs, qi)])
        true = torch.stack([f[:, i] for f, i in zip(b["fields"], qi)]).float()  # (B, 1+K, Q, 5)
        rep = lambda x, n: x[:, None].expand(-1, n, *x.shape[1:]).flatten(0, 1)  # noqa: E731
        with amp(dev):
            z_true = model.encode(grids.flatten(0, 1)).unflatten(0, (B, 1 + K))  # (B, 1+K, c, lattice)
            geo = model.geometry(grids[:, 0, 5:])
            z = model.encode(torch.stack(noisy)) if a.noise_std > 0 else z_true[:, 0]
            z0 = z if a.obs_cond else None  # the start latent, as at eval (noisy when input noise is on)
            if J:
                with torch.no_grad():
                    for _ in range(J):
                        z = model.step(z, geo, z0)
            preds = []
            for k in range(K):
                z = model.step(z, geo, z0)
                preds.append(z)
            z_pred = torch.stack(preds, 1)  # (B, K, c, lattice)
            leads = torch.arange(
                J + 1, J + K + 1, device=dev, dtype=torch.float32
            )  # steps since the observed frame
            ld = lambda v: v[None].expand(B, -1).flatten()  # noqa: E731
            dec = lambda zz, n, v: (
                model.decode(
                    zz.flatten(0, 1),
                    rep(u, n),
                    rep(b["q"], n),
                    rep(b["q_wall"], n),  # noqa: E731
                    rep(types, n),
                    rep(b["cond"], n),
                    rep(true[:, 0], n) if a.ctx else None,
                    ld(v) if a.ctx else None,
                )
                .float()
                .unflatten(0, (B, n))
            )
            p_roll, p_ae = dec(z_pred, K, leads), dec(z_true, 1 + K, torch.cat([leads.new_zeros(1), leads]))
        out = {
            "rec": recon_loss(p_roll, true[:, 1:], "relative_l2_mse"),
            "ae": recon_loss(p_ae, true, "relative_l2_mse"),
        }
        total = out["rec"] + out["ae"]
        zp, zt = (
            z_pred.float().flatten(3).transpose(2, 3),
            z_true[:, 1:].float().flatten(3).transpose(2, 3),
        )  # (B, K, cells, c)
        if a.lat_std:
            zp, zt = (zp - lm) / ls, (zt - lm) / ls
        lat = compute_latent_loss(zp, zt, mse_weight=0.5, cosine_weight=0.5)
        out["lat"] = lat if jepa else lat.detach()
        if jepa:
            pick = torch.randperm(lat_cells, generator=g, device=dev)[: a.sig_cells]
            out["sig"] = torch.stack([sigreg(f[pick]) for f in zt.flatten(0, 1)]).mean()
            total = total + a.w_lat * lat + a.w_sig * out["sig"]
        opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps, 10.0)
        opt.step()
        sched.step()  # noqa: E702
        step += 1
        if not math.isfinite(float(total)):
            raise RuntimeError(f"non-finite loss at {step}")
        if step % a.log_every == 0 or step <= 5:
            with torch.no_grad():  # copy bar at the same nodes
                copy = float((true[:, :1] - true[:, 1:]).square().mean())
                mse = float((p_roll - true[:, 1:]).square().mean())
            if dev == "cuda":
                torch.cuda.synchronize()
            r = {
                "step": step,
                "K": K,
                "sec": round(time.time() - t0, 4),
                **{k: float(v) for k, v in out.items()},
                "total": float(total),
                "roll_mse": mse,
                "copy_mse": copy,
                "skill": 1 - mse / copy,
                "grad_norm": float(gn),
                "lr": sched.get_last_lr()[0],
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0,
                "elapsed_min": round((time.time() - t_start) / 60, 1),
            }
            log.write(json.dumps(r) + "\n")
            log.flush()  # noqa: E702
        if step % a.ckpt_every == 0 or step == a.steps:
            now = model.state_dict()
            if any(not torch.equal(now[k], v) for k, v in frozen.items()):
                raise RuntimeError(f"a frozen weight changed by step {step}")
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step,
                    "args": vars(a),
                    "norm": ds.norm,
                },
                ck + ".tmp",
            )
            os.replace(ck + ".tmp", ck)
    open(os.path.join(a.out, "TRAINED"), "w").write(time.strftime("%F %T"))


@torch.no_grad()
def evaluate(a):
    dev = DEV
    s = torch.load(os.path.join(a.out, "ckpt.pt"), map_location=dev, weights_only=False)
    for k, v in s["args"].items():
        if k not in (
            "out",
            "cmd",
            "eval_steps",
            "eval_amp",
            "tag",
            "anchor",
            "skill",
            "split",
            "max_cases",
            "damp",
            "lite",
        ):
            setattr(a, k, v)
    G = tuple(int(x) for x in a.grid.split(","))
    model = LatGridWM(a).to(dev)
    model.load_state_dict(s["model"])
    model.eval()  # noqa: E702
    dv = data(a, a.split, dev)
    steps = min(a.eval_steps, T_TOTAL - 1)
    pick = (
        set(range(len(dv.ids)))
        if not a.max_cases
        else {int(round(x)) for x in np.linspace(0, len(dv.ids) - 1, a.max_cases)}
    )
    sched_all = (
        json.load(open(a.damp)) if a.damp else None
    )  # {step: s}, or {case: {step: s}} (leave-one-case-out fit)
    mean = torch.as_tensor(np.asarray(dv.mean, np.float32), device=dev)
    std = torch.as_tensor(np.asarray(dv.std, np.float32), device=dev)
    path = os.path.join(a.out, f"eval_{a.tag}.jsonl")
    done = {json.loads(x)["case"] for x in open(path)} if os.path.exists(path) else set()
    fields = list(dv.norm.get("fields", ["p", "rho", "u", "v", "w"]))
    for i, c in enumerate(dv.ids):
        if c in done or i not in pick:
            continue
        t0 = time.time()
        sched = (
            None if sched_all is None else {int(k): float(v) for k, v in sched_all.get(c, sched_all).items()}
        )
        st = dv.case(i)
        lg = static(st, G, a.warp)

        cur = {"k": 0}  # lead (steps since the observed frame) of whatever is being decoded
        x0n = dv.fields(i, 0, 1).float()[0] if a.ctx else None  # (N, 5) normalised observed frame

        def dec(z, chunk=32768):
            ld = torch.tensor([float(cur["k"])], device=dev)
            with amp(dev, a.eval_amp == "bf16"):
                p = torch.cat(
                    [
                        model.decode(
                            z,
                            lg["u"][None, k : k + chunk],
                            st["pos"][None, k : k + chunk],
                            st["wall"][None, k : k + chunk],
                            st["types"][None, k : k + chunk],
                            st["cond"][None],
                            x0n[None, k : k + chunk] if a.ctx else None,
                            ld,
                        ).float()[0]
                        for k in range(0, st["N"], chunk)
                    ]
                )
            return p * std + mean

        def enc(k):
            with amp(dev, a.eval_amp == "bf16"):
                return model.encode(rasterize(dv.fields(i, k, 1).float(), st, G, a.warp))

        staged = set(dv.frames(i))
        scored = [k for k in range(1, steps + 1) if k in staged]
        with amp(dev, a.eval_amp == "bf16"):
            geo = model.geometry(lg["geo"][None])
        z = enc(0)
        z0e = z if getattr(a, "obs_cond", 0) else None
        clim, sk = None, np.full((steps, 3), np.nan)
        if a.skill:
            try:
                from pnm.skill import clim_field, skill

                if (
                    a.split == "train"
                ):  # time mean of the OTHER training cases: the case's own frames stay out of its reference
                    from pnm.damp import clim_field_loo

                    clim = clim_field_loo(dv, i, dev)
                else:
                    clim = clim_field(dv, i, dev)
                first_raw = torch.as_tensor(dv.raw(i, [0])[0], device=dev)
            except Exception as e:  # skill scores are extra; never fail the eval on them
                print("skill scores off:", repr(e), flush=True)
        m0, s0 = (
            z.float().mean((2, 3, 4), keepdim=True),
            z.float().std((2, 3, 4), keepdim=True),
        )  # observed frame's latent moments
        zs, zm = np.full(steps, np.nan), np.full(steps, np.nan)
        d0 = torch.as_tensor(dv.raw(i, [0])[0], device=dev) - dec(
            z
        )  # detail of the context frame the latent lost
        car = {t: np.full(steps, np.nan) for t in CARRY}
        vr, rl = np.full((steps, 5), np.nan), np.full((steps, 5), np.nan)
        fl, on = np.full(steps, np.nan), np.full(steps, np.nan)
        dm = np.full(steps, np.nan)
        bad = []
        for k in range(1, steps + 1):
            cur["k"] = k
            with amp(dev, a.eval_amp == "bf16"):
                z = model.step(z, geo, z0e)
            if (
                a.anchor == "moments"
            ):  # per-channel mean and spread of the lattice held at the observed frame's values
                zf = z.float()
                z = (zf - zf.mean((2, 3, 4), keepdim=True)) / zf.std((2, 3, 4), keepdim=True).clamp_min(
                    1e-6
                ) * s0 + m0
            zs[k - 1] = float((z.float().std((2, 3, 4), keepdim=True) / s0).mean())
            zm[k - 1] = float(((z.float().mean((2, 3, 4), keepdim=True) - m0) / s0).abs().mean())
            if k not in staged:
                continue
            tg = torch.as_tensor(dv.raw(i, [k])[0], device=dev)
            p = dec(z)
            if not torch.isfinite(p).all():
                bad.append(k)
                continue
            rl[k - 1], vr[k - 1] = frame_errors(p, tg)
            if clim is not None:
                sk[k - 1] = skill(p, tg, clim, first_raw)
                if sched is not None:  # lead-time shrink of the anomaly toward the training time mean
                    dm[k - 1] = float(frame_errors(clim + sched[k] * (p - clim), tg)[1].mean())
            if a.lite:
                continue
            for t in CARRY:  # lost detail of the context frame added back, fading as exp(-k / t)
                car[t][k - 1] = float(frame_errors(p + math.exp(-k / t) * d0, tg)[1].mean())
            fl[k - 1] = float(frame_errors(dec(enc(k)), tg)[1].mean())  # encode-decode floor
            if (k - 1) in staged:
                with amp(dev, a.eval_amp == "bf16"):
                    z1 = model.step(enc(k - 1), geo, z0e)
                on[k - 1] = float(frame_errors(dec(z1), tg)[1].mean())  # one step from the truth
        idx = [k - 1 for k in scored]
        row = {
            "case": c,
            "t0": 0,
            "n_steps": steps,
            "channels": fields,
            "rollout": "latgrid_ar",
            "history": 1,
            "scored_steps": scored,
            "roll_vrmse": vr[idx].tolist(),
            "roll_vrmse_mean": vr[idx].mean(1).tolist(),
            "floor_vrmse_mean": fl[idx].tolist(),
            "one_vrmse_mean": on[idx].tolist(),
            "non_finite_steps": bad,
            "anchor": a.anchor,
            "z_std_ratio": zs[idx].tolist(),
            "z_mean_shift": zm[idx].tolist(),
            "acc": sk[idx, 0].tolist(),
            "amp_ratio": sk[idx, 1].tolist(),
            "blend_vrmse_mean": sk[idx, 2].tolist(),
            "damp_vrmse_mean": dm[idx].tolist(),
            "split": a.split,
            "damp": a.damp,
            "damp_s": [sched[k] for k in scored] if sched is not None else [],
            "summary": summarize_record(vr, rl, fields, bad),
            "carry_vrmse_mean": {str(t): car[t][idx].tolist() for t in CARRY},
            "summary_floor": {
                f"vrmse/win_{lo}_{hi}": window_mean(fl, lo, min(hi, steps)) for lo, hi in WINDOWS
            },
            "summary_one": {
                f"vrmse/win_{lo}_{hi}": window_mean(on, lo, min(hi, steps)) for lo, hi in WINDOWS
            },
            "sec": round(time.time() - t0, 1),
        }
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            c,
            {k: round(v, 4) for k, v in row["summary"].items() if k.startswith("vrmse/win_")},
            "step1",
            round(float(vr[0].mean()), 4),
            "floor1",
            round(float(fl[0]), 4),
            flush=True,
        )
    rows = [json.loads(x) for x in open(path)]
    summ = {
        "tag": a.tag,
        "anchor": a.anchor,
        "split": a.split,
        "model": "latgrid_ar",
        "ckpt_step": int(s["step"]),
        **aggregate(rows),
    }
    json.dump(summ, open(os.path.join(a.out, f"eval_{a.tag}_summary.json"), "w"), indent=1)
    print({k[6:]: round(v, 4) for k, v in summ.items() if k.startswith("vrmse/win_")}, flush=True)
    if a.tag == "latent":
        open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%F %T"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--objective", default="jepa", choices=["jepa", "recon"])
    ap.add_argument("--grid", default="96,64,32")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--c", type=int, default=20, help="numbers per latent cell")
    ap.add_argument("--warp", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--dec-width", type=int, default=256)
    ap.add_argument("--geo-c", type=int, default=16)
    ap.add_argument("--pred-width", type=int, default=128)
    ap.add_argument("--pred-blocks", type=int, default=9)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--queries", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise-std", type=float, default=1.0)
    ap.add_argument("--w-lat", type=float, default=1.0)
    ap.add_argument(
        "--w-sig", type=float, default=0.00125, help="0.01 * 512 / 4096 cells sampled, the recipe's scaling"
    )
    ap.add_argument("--sig-cells", type=int, default=4096)
    ap.add_argument("--k-start", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--k-ramp-frac", type=float, default=0.4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=399)
    ap.add_argument(
        "--ctx",
        type=int,
        default=0,
        help="1 = decoder reads the observed frame's values at each query and the lead time",
    )
    ap.add_argument(
        "--obs-cond",
        type=int,
        default=0,
        help="1 = observed frame's lattice is a predictor input at every step",
    )
    ap.add_argument(
        "--pre-max",
        type=int,
        default=0,
        help="train: roll 0..N steps without gradient before the K trained steps",
    )
    ap.add_argument(
        "--skill",
        type=int,
        default=1,
        help="eval: anomaly correlation and amplitude ratio against the time-mean field",
    )
    ap.add_argument("--tag", default="latent", help="eval: output name eval_<tag>.jsonl")
    ap.add_argument(
        "--split",
        default="val",
        choices=["val", "train"],
        help="eval: train = fit set for the damping schedule",
    )
    ap.add_argument(
        "--max-cases", type=int, default=0, help="eval: evenly spaced subset of the split's cases (0 = all)"
    )
    ap.add_argument("--damp", default="", help="eval: JSON {step: shrink}; adds damp_vrmse_mean")
    ap.add_argument("--lite", type=int, default=0, help="eval: 1 = skip the floor, one-step and carry extras")
    ap.add_argument(
        "--anchor",
        default="none",
        choices=["none", "moments"],
        help="eval: hold the lattice's per-channel moments at the observed frame's",
    )
    ap.add_argument(
        "--eval-amp",
        default="none",
        choices=["none", "bf16"],
        help="rollout precision; none = fp32, as pnm.eval3d",
    )
    ap.add_argument(
        "--init-from",
        default="",
        help="checkpoint giving the encoder, decoder and geometry net (with --freeze-encdec 1)",
    )
    ap.add_argument(
        "--freeze-encdec", type=int, default=0, help="1 = freeze them and train a fresh predictor only"
    )
    ap.add_argument(
        "--freeze-geo",
        type=int,
        default=1,
        help="with --freeze-encdec 1: 0 = the geometry net starts fresh and is trained too",
    )
    ap.add_argument(
        "--lat-std",
        type=int,
        default=0,
        help="1 = latent loss on latents standardised per channel (fixed training mean/std)",
    )
    a = ap.parse_args()
    if bool(a.init_from) != bool(a.freeze_encdec) or (a.lat_std and not a.freeze_encdec):
        ap.error("--init-from and --freeze-encdec 1 go together; --lat-std 1 needs both")
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
