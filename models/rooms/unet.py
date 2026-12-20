"""External baseline: PhysicsNeMo's own datacenter recipe (examples/cfd/datacenter/train.py + conf/config.yaml),
trained on our 96 training cases and scored on our 24 validation cases. Resumable (re-run the same command).

Kept from the recipe, line for line: inputs (wallDistance + the 9-channel sinusoidal grid embedding), outputs
(Ux, Uy, Uz, T, p), the UNet (in 10, out 5, depth 5, feature maps 32..512, 2 conv blocks, PhysicsNeMo defaults:
groupnorm, gradient checkpointing), loss F.mse_loss(out * mask, pred * mask), Adam (lr 1e-3, betas 0.9/0.999,
wd 0, fused), ExponentialLR gamma 0.99975 stepped per minibatch, fp32, per-epoch shuffle seeded by the epoch.
Changed: (1) paths (cached arrays, see prepare.py: the recipe reader's own arrays, parity-checked; its
per-point Python parse takes 16.6 s per case, so an epoch would wait 27 min on the loader); (2) step budget
in train-minutes instead of 260 epochs; (3) logging: time-based checkpoints, validation every VAL_MIN
train-minutes, per-field metrics json, timing and memory. Batch size is the recipe's 2 unless it does not
fit a 24 GB card (the README asks for 80 GB), then 1 (recorded in config.json).
"""

import importlib.util
import json
import os
import queue
import random
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dc_common as D  # noqa: E402

RECIPE = os.environ.get("DC_RECIPE", "/content/superwing/physicsnemo/examples/cfd/datacenter")
from physicsnemo.models.unet import UNet  # noqa: E402


def _recipe_fn(name):
    """reshape_fortran verbatim from the recipe's train.py (its module imports DALI/vtk, so read the source)."""
    import ast

    src = open(f"{RECIPE}/train.py").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"{RECIPE}/train.py", "exec"), ns)
    return ns[name]


reshape_fortran = _recipe_fn("reshape_fortran")
CFG = OmegaConf.load(f"{RECIPE}/conf/config.yaml")
nx, ny, nz = D.NX, D.NY, D.NZ


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pos_embed_np():  # verbatim from train.py main()
    x = np.linspace(-1, 1, nx)
    y = np.linspace(-1, 1, ny)
    z = np.linspace(-1, 1, nz)
    xv, yv, zv = np.meshgrid(x, y, z, indexing="ij")
    x_freq_sin = np.sin(xv * 72 * np.pi / 2)
    x_freq_cos = np.cos(xv * 72 * np.pi / 2)
    y_freq_sin = np.sin(yv * 8 * np.pi / 2)
    y_freq_cos = np.cos(yv * 8 * np.pi / 2)
    z_freq_sin = np.sin(zv * 8 * np.pi / 2)
    z_freq_cos = np.cos(zv * 8 * np.pi / 2)
    return np.stack(
        (xv, x_freq_sin, x_freq_cos, yv, y_freq_sin, y_freq_cos, zv, z_freq_sin, z_freq_cos), axis=0
    )


def build_model(dev, seed):
    torch.manual_seed(seed)
    return UNet(
        in_channels=10,
        out_channels=5,
        model_depth=5,
        feature_map_channels=[32, 32, 64, 64, 128, 128, 256, 256, 512, 512],
        num_conv_blocks=2,
    ).to(dev)


def build_opt(model):
    opt = torch.optim.Adam(
        model.parameters(),
        betas=(0.9, 0.999),
        lr=float(CFG.start_lr),
        weight_decay=0.0,
        fused=torch.cuda.is_available(),
    )
    return opt, torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(CFG.lr_scheduler_gamma))


def split_io(x, pe):
    """x (bs, N, 7) -> invar, outvar, mask exactly as train.py."""
    bs, _, chans = x.shape
    var = reshape_fortran(x, (bs, nx, ny, nz, chans))
    mask = torch.permute(var[..., 6:7], (0, 4, 1, 2, 3))
    invar = torch.permute(var[..., 5:6], (0, 4, 1, 2, 3))  # Grab Wall Distance
    invar = torch.cat((invar, pe[:bs]), axis=1)
    outvar = torch.permute(var[..., 0:5], (0, 4, 1, 2, 3))  # Grab U components, T and P
    return invar, outvar, mask


class Feeder:
    """Background reader: epoch e order = arange(n) shuffled by default_rng(seed=e) (as the recipe's DALI
    source), batches of bs, pinned host tensors. Resumes at (epoch, offset in batches)."""

    def __init__(self, names, bs, epoch, offset):
        self.names, self.bs = names, bs
        self.q = queue.Queue(maxsize=3)
        self.ep, self.off = epoch, offset
        threading.Thread(target=self.run, daemon=True).start()

    def order(self, e):
        idx = np.arange(len(self.names))
        np.random.default_rng(seed=e).shuffle(idx)
        return idx

    def run(self):
        e, off = self.ep, self.off
        while True:
            idx = self.order(e)
            nb = len(idx) // self.bs
            for b in range(off, nb):
                arr = np.stack(
                    [np.asarray(D.load("train", self.names[i])) for i in idx[b * self.bs : (b + 1) * self.bs]]
                )
                t = torch.from_numpy(arr)
                self.q.put((e, b, t.pin_memory() if torch.cuda.is_available() else t))
            e, off = e + 1, 0

    def get(self):
        return self.q.get()


@torch.no_grad()
def evaluate(model, pe1, dev, vpts, full=True):
    """Per case: recipe val loss (masked MSE over the padded grid, train.py validation_step), and per-field
    relative L2 on (a) the fixed sample of N_VAL_PTS valid points shared with the AeroJEPA arm and
    (b) all valid points."""
    model.eval()
    rows = []
    for name in D.split_names("val"):
        x = torch.from_numpy(np.array(D.load("val", name))).to(dev)[None]
        invar, outvar, mask = split_io(x, pe1)
        pred = model(invar)
        recipe_mse = float(F.mse_loss(outvar * mask, pred * mask))
        # (5, nx, ny, nz) -> flat original point order n = ix + nx*(iy + ny*iz)
        pf = pred[0].permute(0, 3, 2, 1).reshape(5, -1)
        tf = x[0, :, :5].T
        si = torch.from_numpy(vpts[name]).to(dev)
        row = {"case": name, "recipe_mse": recipe_mse}
        row.update({"s/" + k: v for k, v in D.field_metrics(pf[:, si].T, tf[:, si].T).items()})
        row["s/MAE_T"] = float((pf[3, si] - tf[3, si]).abs().mean()) * D.CH_STD[3]
        if full:
            vi = torch.nonzero(x[0, :, 6] > 0.5).squeeze(1)
            row.update({"all/" + k: v for k, v in D.field_metrics(pf[:, vi].T, tf[:, vi].T).items()})
        rows.append(row)
        del x, invar, outvar, mask, pred, pf, tf
    model.train()
    return D.mean_rows(rows), rows


@torch.no_grad()
def query_bench(model, pe1, dev, reps=3):
    """Time to answer 1M point queries = one full-grid forward (the UNet has no per-point path) + gather of
    1M valid points + copy to host. Peak memory of that inference."""
    model.eval()
    name = D.split_names("val")[0]
    x = torch.from_numpy(np.array(D.load("val", name))).to(dev)[None]
    invar, _, _ = split_io(x, pe1)
    vi = torch.nonzero(x[0, :, 6] > 0.5).squeeze(1)
    g = torch.Generator(device="cpu").manual_seed(0)
    q = vi[torch.randperm(len(vi), generator=g)[:1_000_000].to(dev)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(reps + 1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        pred = model(invar)
        out = pred[0].permute(0, 3, 2, 1).reshape(5, -1)[:, q].T.float().cpu()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        del pred
    peak = torch.cuda.max_memory_allocated()
    model.train()
    return dict(
        n_queries=int(out.shape[0]),
        sec_median=float(np.median(ts[1:])),
        sec_all=ts,
        peak_GiB=peak / 2**30,
        peak_above_inputs_GiB=(peak - base) / 2**30,
        grid_points=D.NPTS,
        note="full-grid forward is needed for any number of queries",
    )


def main():
    out = os.environ.get("OUT", "/content/datacenter/runs/unet_recipe_fast")
    BF16 = int(os.environ.get("BF16", 1))
    COMPILE = int(os.environ.get("COMPILE", 1))
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(BF16))
    budget = float(os.environ.get("BUDGET_MIN", 60)) * 60
    val_min = float(os.environ.get("VAL_MIN", 12)) * 60
    ckpt_min = float(os.environ.get("CKPT_MIN", 5)) * 60
    seed = int(os.environ.get("SEED", 0))
    smoke = int(os.environ.get("SMOKE_STEPS", 0))
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda:0")
    _g = torch.empty(int(1.5e9), dtype=torch.uint8, device=dev)
    del _g  # queue daemon sees this GPU as busy at once
    random.seed(seed)
    np.random.seed(seed)
    names = D.split_names("train")
    vpts = D.val_points()
    pe = torch.from_numpy(pos_embed_np()).float().to(dev)[None]
    last = f"{out}/last.pt"
    st = dict(step=0, epoch=0, offset=0, train_sec=0.0, last_val=0.0, bs=None, best=None, hist=[])
    ck = torch.load(last, map_location=dev, weights_only=False) if os.path.exists(last) else None
    if ck:
        st = ck["state"]
        log("RESUME", {k: st[k] for k in ("step", "epoch", "offset", "train_sec", "bs")})

    def probe(b):
        m = build_model(dev, seed)
        o, _ = build_opt(m)
        x = torch.from_numpy(np.stack([np.asarray(D.load("train", names[i])) for i in range(b)])).to(dev)
        invar, outvar, mask = split_io(x, pe.repeat(b, 1, 1, 1, 1))
        with ac():
            p = m(invar)
        F.mse_loss(outvar * mask, p.float() * mask).backward()
        o.step()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2**30

    if st["bs"] is None:  # recipe batch 2 if it fits on this card
        for bs in sorted({int(os.environ.get("BATCH", CFG.train_batch_size)), 1}, reverse=True):
            try:
                st["probe_peak_GiB"] = probe(bs)
                log(f"batch {bs} fits: peak {st['probe_peak_GiB']:.2f} GiB")
                break
            except torch.cuda.OutOfMemoryError:
                log(f"batch {bs} OOM on this card")
                if bs == 1:
                    raise
            finally:
                torch.cuda.empty_cache()
        st["bs"] = bs
    bs = st["bs"]
    pe_b = pe.repeat(bs, 1, 1, 1, 1)
    model = build_model(dev, seed)
    opt, sched = build_opt(model)
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
    cmodel = torch.compile(model) if COMPILE else model
    nparam = sum(p.numel() for p in model.parameters())
    conf = dict(
        arm="unet_recipe",
        params=nparam,
        batch_size=bs,
        recipe_batch_size=int(CFG.train_batch_size),
        lr=float(CFG.start_lr),
        gamma=float(CFG.lr_scheduler_gamma),
        precision="bf16" if BF16 else "fp32",
        compiled=bool(COMPILE),
        budget_train_min=budget / 60,
        val_every_train_min=val_min / 60,
        n_train=len(names),
        n_val=len(vpts),
        val_points_per_case=D.N_VAL_PTS,
        steps_per_epoch=len(names) // bs,
        metric="per case: recipe masked MSE; per-field rel L2 (phys = recipe constants, norm = dataset units) "
        "on the shared fixed sample (s/) and on all valid points (all/); mean over 24 val cases",
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    json.dump(conf, open(f"{out}/config.json", "w"), indent=1)
    logf = open(f"{out}/train.jsonl", "a")
    torch.cuda.reset_peak_memory_stats()
    feeder = Feeder(names, bs, st["epoch"], st["offset"])
    steps_per_epoch = len(names) // bs
    last_ck, session, step_ms, wait_ms = time.time(), 0, [], []

    def save():
        obj = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            state=st,
            rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
        )
        torch.save(obj, last + ".tmp")
        os.replace(last + ".tmp", last)

    def validate(final=False):
        t = time.time()
        m, rows = evaluate(model, pe[:1], dev, vpts)
        m.update(
            step=st["step"],
            epoch=st["step"] / steps_per_epoch,
            train_sec=round(st["train_sec"], 1),
            eval_sec=round(time.time() - t, 1),
        )
        st["hist"].append(m)
        if st["best"] is None or m["s/phys/U"] < st["best"]["s/phys/U"]:
            st["best"] = m
            torch.save(model.state_dict(), f"{out}/best_model.pt.tmp")
            os.replace(f"{out}/best_model.pt.tmp", f"{out}/best_model.pt")
        st["last_val"] = st["train_sec"]
        log(
            "VAL",
            json.dumps(dict(step=st["step"], recipe_mse=round(m["recipe_mse"], 5), **D.headline(m, "s/"))),
        )
        json.dump(
            dict(
                conf=conf,
                latest=m,
                best=st["best"],
                hist=st["hist"],
                per_case_latest=rows,
                peak_train_GiB=torch.cuda.max_memory_allocated() / 2**30,
                step_ms_median=float(np.median(step_ms)) if step_ms else None,
                data_wait_ms_median=float(np.median(wait_ms)) if wait_ms else None,
            ),
            open(f"{out}/metrics.json.tmp", "w"),
            indent=1,
        )
        os.replace(f"{out}/metrics.json.tmp", f"{out}/metrics.json")
        save()

    model.train()
    while st["train_sec"] < budget and not (smoke and session >= smoke):
        t0 = time.perf_counter()
        e, b, xh = feeder.get()
        x = xh.to(dev, non_blocking=True)
        t1 = time.perf_counter()
        # ---- recipe training step (train.py) ----
        opt.zero_grad()
        invar, outvar, mask = split_io(x, pe_b)
        with ac():
            pred_outvar = cmodel(invar)
        pred_outvar = pred_outvar.float()
        outvar = outvar * mask
        pred_outvar = pred_outvar * mask
        loss = F.mse_loss(outvar, pred_outvar)
        loss.backward()
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        st["train_sec"] += dt
        st["step"] += 1
        st["epoch"], st["offset"] = (e, b + 1) if b + 1 < steps_per_epoch else (e + 1, 0)
        session += 1
        step_ms.append(dt * 1e3)
        wait_ms.append((t1 - t0) * 1e3)
        if st["step"] % 10 == 0 or session <= 5:
            rec = dict(
                step=st["step"],
                loss=float(loss),
                lr=sched.get_last_lr()[0],
                ms=dt * 1e3,
                wait_ms=(t1 - t0) * 1e3,
                train_sec=round(st["train_sec"], 1),
                epoch=e,
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if st["step"] % 50 == 0 or session <= 5:
                log("step", json.dumps(rec))
        if st["train_sec"] - st["last_val"] >= val_min:
            validate()
            last_ck = time.time()
        elif time.time() - last_ck >= ckpt_min:
            save()
            last_ck = time.time()
    log(f"TRAIN_DONE step={st['step']} train_sec={st['train_sec']:.1f}")
    validate(final=True)
    qb = query_bench(model, pe[:1], dev)
    log("QUERY", json.dumps(qb))
    mj = json.load(open(f"{out}/metrics.json"))
    mj["query_1M"] = qb
    mj["final"] = True
    json.dump(mj, open(f"{out}/metrics.json.tmp", "w"), indent=1)
    os.replace(f"{out}/metrics.json.tmp", f"{out}/metrics.json")
    log("DONE")


if __name__ == "__main__":
    main()
