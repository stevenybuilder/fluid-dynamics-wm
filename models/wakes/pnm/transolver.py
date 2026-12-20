"""External 3D baseline: autoregressive PhysicsNeMo Transolver on the same staged TurtLES nodes, cases, frames,
normalisation and scorer as the latent forecaster.

State = the normalised field at the nodes. Input per node: the last H frames (H = 2: one frame of a sampled field is
not a full state) + position, Fourier position, wall distance, node type, Reynolds
number. Output: the change to the next frame. The reported comparison uses 9,250 steps, batch 2,
unrolled K = 1 -> 4 over the first 40% of steps, input noise of one step's RMS on the context frames, bf16. Each
step trains on a random subset of Q nodes (Transolver is discretisation-free); evaluation runs on all nodes.

  train: python -m pnm.transolver train --out RUN [--plus 1]
  eval:  python -m pnm.transolver eval  --out RUN      -> RUN/eval_latent.jsonl (same row format as pnm.eval3d)
Evaluation: context frames 0..H-1, rollout to frame 399; step k = frame k, so steps 1..H-1 are not scored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

import pnm  # noqa: F401
from physicsnemo.models.transolver import Transolver

from pnm.evaluate import T_TOTAL, aggregate, frame_errors, summarize_record
from pnm.train_step import recon_loss
from pnm.turtles import TurtLES

REF = "/content/run/results/turtles3d/noise_jepa_s0_8000/ckpt.pt"
CASES = "/content/run/results/turtles3d/pair_cases.json"
NF = 4  # Fourier octaves
DEV = os.environ.get("TAR_DEVICE", "cuda")  # cpu only for a code smoke test


def embed(s, idx=None):
    """(N or Q, 3 + 6*NF + 1 + 4 + 1) static node features of one case."""
    pick = (lambda x: x) if idx is None else (lambda x: x[idx])
    pos = pick(s["pos"])
    fr = torch.cat([f(pos * (2.0**k) * math.pi) for k in range(NF) for f in (torch.sin, torch.cos)], -1)
    return torch.cat([pos, fr, pick(s["wall"]), pick(s["types"]), s["cond"].expand(len(pos), 1)], -1)


EMB = 3 + 6 * NF + 1 + 4 + 1


def build(a):
    return Transolver(
        functional_dim=5 * a.history + (5 if getattr(a, "frame0", 0) else 0),
        out_dim=5,
        embedding_dim=EMB,
        n_layers=a.layers,
        n_hidden=a.hidden,
        n_head=8,
        slice_num=a.slices,
        use_te=False,
        time_input=False,
        plus=bool(a.plus),
    )


def step_fn(model, hist, emb, f0=None):
    """hist: list of H tensors (B, N, 5), oldest first; f0: the last observed frame, given again at every step
    (--frame0 1). Returns the next frame (B, N, 5)."""
    out = model(torch.cat(hist if f0 is None else hist + [f0], -1), emb)
    return hist[-1] + out.float()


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


def train(a):
    dev = DEV
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    model = build(a).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warm)
            * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
        ),
    )
    ck, step = os.path.join(a.out, "ckpt.pt"), 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])  # noqa: E702
        step = s["step"]
    ds = data(a, "train", dev)
    json.dump(
        {"cases": list(ds.ids), "args": vars(a), "params": sum(p.numel() for p in model.parameters())},
        open(os.path.join(a.out, "train_cases.json"), "w"),
        indent=1,
    )
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    H, t_start = a.history, time.time()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    while step < a.steps:
        t0 = time.time()
        K = int(round(a.k_start + (a.k_max - a.k_start) * min(1.0, step / max(1.0, a.k_ramp_frac * a.steps))))
        J = int(np.random.default_rng([a.seed, step, 7]).integers(0, a.pre_max + 1)) if a.pre_max > 0 else 0
        b = ds.sample(a.seed, step, a.batch, H + K + J, a.queries, h=H)
        f = torch.stack([x[:, q] for x, q in zip(b["fields"], b["q_idx"])]).float()  # (B, H+K, Q, 5)
        emb = torch.stack([embed(s, q) for s, q in zip(b["cases"], b["q_idx"])])
        rms = (f[:, 1:] - f[:, :-1]).square().mean((0, 1, 2)).sqrt()  # one step's RMS per field
        g = torch.Generator(device=dev).manual_seed(a.seed * 1000003 + step)
        hist = [
            f[:, j] + a.noise_std * rms * torch.randn(f[:, j].shape, generator=g, device=dev)
            for j in range(H)
        ]
        f0 = f[:, H - 1] if a.frame0 else None  # the last observed frame, clean
        if J:  # roll J steps without gradient so the K trained steps sit at lags J+1..J+K from the observed frame
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                for _ in range(J):
                    hist = hist[1:] + [step_fn(model, hist, emb, f0)]
        loss, per = 0.0, []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            for k in range(K):
                nxt = step_fn(model, hist, emb, f0)
                tgt = f[:, H + J + k]
                # --loss relative_l2_mse = the lattice forecaster's field loss (pnm/train_step.recon_loss), tracker row 150
                e = (nxt - tgt).square().mean() if a.loss == "mse" else recon_loss(nxt.float(), tgt, a.loss)
                per.append(float(e))
                loss = loss + e / K
                hist = hist[1:] + [nxt]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()  # noqa: E702
        step += 1
        if step % a.log_every == 0 or step <= 5:
            with torch.no_grad():  # copy bar at the same nodes: error of repeating the last context frame
                copy = [float((f[:, H + J - 1] - f[:, H + J + k]).square().mean()) for k in range(K)]
            if dev == "cuda":
                torch.cuda.synchronize()
            r = {
                "step": step,
                "K": K,
                "J": J,
                "sec": round(time.time() - t0, 4),
                "loss": float(loss),
                "mse_k": per,
                "copy_mse_k": copy,
                "skill_k1": 1 - per[0] / copy[0],
                "skill_kK": 1 - per[-1] / copy[-1],
                "grad_norm": float(gn),
                "lr": sched.get_last_lr()[0],
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0,
                "elapsed_min": round((time.time() - t_start) / 60, 1),
            }
            log.write(json.dumps(r) + "\n")
            log.flush()  # noqa: E702
        if step % a.ckpt_every == 0 or step == a.steps:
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
        if k not in ("out", "cmd", "eval_steps", "tag", "eval_chunks", "skill"):
            setattr(a, k, v)
    model = build(a).to(dev)
    model.load_state_dict(s["model"])
    model.eval()  # noqa: E702
    dv = data(a, "val", dev)
    H, steps = a.history, min(a.eval_steps, T_TOTAL - 1)
    mean = torch.as_tensor(np.asarray(dv.mean, np.float32), device=dev)
    std = torch.as_tensor(np.asarray(dv.std, np.float32), device=dev)
    path = os.path.join(a.out, f"eval_{a.tag}.jsonl")
    done = {json.loads(x)["case"] for x in open(path)} if os.path.exists(path) else set()
    fields = list(dv.norm.get("fields", ["p", "rho", "u", "v", "w"]))
    for i, c in enumerate(dv.ids):
        if c in done:
            continue
        t0 = time.time()
        st = dv.case(i)
        emb = embed(st)[None]
        staged = set(dv.frames(i))
        scored = [k for k in range(H, steps + 1) if k in staged]
        hist = [x[None].float() for x in dv.fields(i, 0, H)]
        f0 = hist[-1] if getattr(a, "frame0", 0) else None
        clim, sk = None, np.full((steps, 3), np.nan)
        if a.skill:
            try:
                from pnm.skill import clim_field, skill

                clim, first_raw = clim_field(dv, i, dev), torch.as_tensor(dv.raw(i, [0])[0], device=dev)
            except Exception as e:  # skill scores are extra; never fail the eval on them
                print("skill scores off:", repr(e), flush=True)
        chunks = None
        if a.eval_chunks > 1:  # score in node subsets of the training size (fixed random partition per wing)
            perm = torch.randperm(emb.shape[1], generator=torch.Generator().manual_seed(0)).to(dev)
            chunks = list(perm.chunk(a.eval_chunks))
        vr, rl = np.full((steps, 5), np.nan), np.full((steps, 5), np.nan)
        bad = []
        for k in range(H, steps + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                if chunks is None:
                    nxt = step_fn(model, hist, emb, f0)
                else:
                    nxt = torch.empty_like(hist[-1])
                    for ch in chunks:
                        nxt[:, ch] = step_fn(
                            model, [h[:, ch] for h in hist], emb[:, ch], None if f0 is None else f0[:, ch]
                        )
            hist = hist[1:] + [nxt]
            if k in staged:
                if not torch.isfinite(nxt).all():
                    bad.append(k)
                    continue
                tg = torch.as_tensor(dv.raw(i, [k])[0], device=dev)
                rl[k - 1], vr[k - 1] = frame_errors(nxt[0] * std + mean, tg)
                if clim is not None:
                    sk[k - 1] = skill(nxt[0] * std + mean, tg, clim, first_raw)
        idx = [k - 1 for k in scored]
        row = {
            "case": c,
            "t0": 0,
            "n_steps": steps,
            "channels": fields,
            "rollout": "transolver_ar",
            "history": H,
            "scored_steps": scored,
            "roll_vrmse": vr[idx].tolist(),
            "roll_vrmse_mean": vr[idx].mean(1).tolist(),
            "non_finite_steps": bad,
            "acc": sk[idx, 0].tolist(),
            "amp_ratio": sk[idx, 1].tolist(),
            "blend_vrmse_mean": sk[idx, 2].tolist(),
            "summary": summarize_record(vr, rl, fields, bad),
            "sec": round(time.time() - t0, 1),
        }
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            c, {k: round(v, 4) for k, v in row["summary"].items() if k.startswith("vrmse/win_")}, flush=True
        )
    rows = [json.loads(x) for x in open(path)]
    summ = {
        "tag": a.tag,
        "eval_chunks": a.eval_chunks,
        "split": "val",
        "model": "transolver_ar",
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
    ap.add_argument("--history", type=int, default=2)
    ap.add_argument(
        "--frame0", type=int, default=0, help="1 = the last observed frame is an input at every step"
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
        "--eval-chunks", type=int, default=1, help="eval: step the model on this many node subsets"
    )
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--queries", type=int, default=16384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--slices", type=int, default=64)
    ap.add_argument("--plus", type=int, default=0, help="1 = Transolver++")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument(
        "--loss", default="mse", choices=["mse", "relative_l2_mse"], help="training loss per rollout step"
    )
    ap.add_argument("--noise-std", type=float, default=1.0)
    ap.add_argument("--k-start", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--k-ramp-frac", type=float, default=0.4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=399)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
