"""HiLiftAeroML surface subset (prepare_aircraft.py): one trainer, equal training time per arm.
  arms   : latsurf (latsurf.py, the unified lattice model)  |  transolver (PhysicsNeMo Transolver)
  data   : <data>/samples/<stem>.npy, (<=1M, 7) float32 = x y z cp cf_x cf_y cf_z; subset.json train / val stems.
           Validation geometries are unseen (the release splits by geometry). This release has no surface normals,
           so the lattice model gets zero normals (its local-geometry step still sees neighbour offsets).
  target : cp and the cf 3-vector, standardized by training-subset statistics (cp: mean, std; cf: one joint std).
  loss   : MSE on standardized targets + per-sample relative L2 of cp and of cf (the reported metric), same for all arms.
  metric : per validation sample, relative L2 of cp and of the cf vector over the scored points; mean over samples;
           score = mean of the two.
  budget : --budget-min of synchronized train-step time (loader and validation excluded, as the DrivAerML matrix);
           cosine learning rate over the budget; EMA weights are evaluated. Resumable from last.pt.
python aircraft.py --run NAME --arm latsurf --geo 1 --attn 1 --budget-min 60"""

import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

CENTER = torch.tensor(
    [1359.0, 580.0, 373.0]
)  # inches, release frame: x 92..2626, y 0..1160 (half span), z 17..729
SCALE = 8.2e-4  # isotropic -> x half-extent 1.04, inside the lattice box (1.1, 0.6, 0.6)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def aoa_of(stem):
    return float(stem.split("_AoA_")[1])


def cond_of(stem, dev):
    a = math.radians(aoa_of(stem))
    return torch.tensor([math.cos(a), math.sin(a), aoa_of(stem) / 20.0], device=dev)


class Data:
    def __init__(self, root, stems, limit=0, normals=0):
        self.stems = stems[:limit] if limit else stems
        self.x = [torch.from_numpy(np.load(f"{root}/samples/{s}.npy")) for s in self.stems]
        if normals:  # estimated normals (hilift/est_normals.py), columns 7:10
            self.x = [
                torch.cat(
                    [x, torch.from_numpy(np.load(f"{root}/normals/{s}.npy")[:, :3].astype(np.float32))], 1
                )
                for x, s in zip(self.x, self.stems)
            ]

    def stats(self, n=64):
        y = torch.cat([x[::50, 3:7] for x in self.x[:n]])
        return dict(cp_mean=float(y[:, 0].mean()), cp_std=float(y[:, 0].std()), cf_std=float(y[:, 1:].std()))


def split_xy(rows, st, dev):
    rows = rows.to(dev, non_blocking=True).float()
    pos = (rows[:, :3] - CENTER.to(dev)) * SCALE
    if rows.shape[1] > 7:  # estimated normals ride along as columns 3:6 of the position tensor
        pos = torch.cat([pos, rows[:, 7:10]], -1)
    y = torch.cat([(rows[:, 3:4] - st["cp_mean"]) / st["cp_std"], rows[:, 4:7] / st["cf_std"]], -1)
    return pos, y


def fourier(p, nf=6):
    a = p[..., None] * (2.0 ** torch.arange(nf, device=p.device) * math.pi)
    return torch.cat([torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class Arm:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        torch.manual_seed(a.seed)
        if a.arm == "latsurf":
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from latsurf import LatSurf

            self.model = LatSurf(
                vox=tuple(a.vox),
                stride=a.stride,
                d=a.d,
                width=a.width,
                geo=a.geo,
                attn=a.attn,
                k=a.k,
                anchors=a.anchors,
                use_latent=a.use_latent,
                blocks=getattr(a, "blocks", 3),
                lat_gate=getattr(a, "lat_gate", 0),
                cond_q=getattr(a, "cond_q", 0),
            )
            self.latent = self.model.latent_numbers()
            if a.knn != "torch":  # CUDA C++ / Warp kernel (gpu/knn_ops.py); exact search, no gradient needed
                sys.path.insert(0, a.gpu_dir)
                from knn_ops import knn as _knn

                LatSurf.knn_fn = staticmethod(lambda p, q, k: _knn(p, q, k, a.knn))
        else:
            import torch.fx.experimental.symbolic_shapes as _ss  # this box's torch lacks one symbol FLARE imports

            if not hasattr(_ss, "has_static_value"):
                _ss.has_static_value = lambda *x, **k: False
            from physicsnemo.models.transolver import Transolver

            # PhysicsNeMo external_aerodynamics transformer_models conf/model/transolver.yaml sizes
            self.model = Transolver(
                functional_dim=3 + 36 + 3 + 3 * getattr(a, "normals", 0),
                out_dim=4,
                embedding_dim=3,
                n_layers=8,
                n_hidden=256,
                n_head=8,
                slice_num=a.slices,
                use_te=False,
                time_input=False,
                plus=False,
            )
            self.latent = 0
        self.model.to(dev)

    def forward(self, model, cpos, cond, q, chunk):
        qn = q[:, 3:] if q.shape[1] > 3 else None
        q = q[:, :3]
        if self.a.arm == "latsurf":
            z = torch.zeros_like
            cn = cpos[:, 3:] if cpos.shape[1] > 3 else z(cpos[:, :3])
            return model(cpos[:, :3], cn, cond, q, qn if qn is not None else z(q), chunk=chunk)
        fx = torch.cat([q, fourier(q), cond.expand(len(q), 3)] + ([qn] if qn is not None else []), -1)
        return model(fx[None], q[None])[0]

    @torch.no_grad()
    def predict(self, model, cpos, cond, q):
        a = self.a
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.arm == "latsurf":
                return self.forward(model, cpos, cond, q, a.chunk).float()
            out = torch.empty(
                len(q), 4, device=q.device
            )  # Transolver sees random point sets: seeded random partition
            g = torch.Generator(device=q.device).manual_seed(7)
            p = torch.randperm(len(q), device=q.device, generator=g)
            for s in range(0, len(q), a.nq):
                j = p[s : s + a.nq]
                out[j] = self.forward(model, None, cond, q[j], 0).float()
            return out


def rel_l2(p, y):
    return (p - y).norm() / y.norm().clamp_min(1e-12)


def loss_fn(pred, y):
    return F.mse_loss(pred, y) + 0.5 * (rel_l2(pred[:, :1], y[:, :1]) + rel_l2(pred[:, 1:], y[:, 1:]))


@torch.no_grad()
def validate(arm, model, val, st, n_cases, n_pts, dev):
    model.eval()
    rows = []
    nv = len(
        val.x
    )  # interim checks: spread the cases over the whole list (sorted by geometry) instead of the first few
    ks = (
        range(nv)
        if not n_cases or n_cases >= nv
        else sorted({int(round(i)) for i in np.linspace(0, nv - 1, n_cases)})
    )
    for k in ks:
        x = val.x[k]
        g = torch.Generator().manual_seed(1000 + k)
        qi = torch.randperm(len(x), generator=g)[:n_pts] if n_pts and n_pts < len(x) else torch.arange(len(x))
        ci = torch.randint(0, len(x), (arm.a.nc,), generator=g)
        cpos, _ = split_xy(x[ci], st, dev)
        q, y = split_xy(x[qi], st, dev)
        pred = arm.predict(model, cpos, cond_of(val.stems[k], dev), q)
        cp_p, cp_t = pred[:, 0] * st["cp_std"] + st["cp_mean"], y[:, 0] * st["cp_std"] + st["cp_mean"]
        rows.append(
            dict(
                case=val.stems[k],
                cp_l2=float(rel_l2(cp_p, cp_t)),
                cf_l2=float(rel_l2(pred[:, 1:], y[:, 1:])),
                cp_mae=float((cp_p - cp_t).abs().mean()),
                n=len(qi),
            )
        )
    model.train()
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("cp_l2", "cf_l2", "cp_mae")}
    out["score"] = 0.5 * (out["cp_l2"] + out["cf_l2"])
    out["n_cases"] = len(rows)
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", required=True, choices=["latsurf", "transolver"])
    ap.add_argument("--data", default="/content/hilift/data")
    ap.add_argument("--out", default="/content/hilift/runs")
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--val-min", type=float, default=15.0)
    ap.add_argument("--ckpt-min", type=float, default=5.0)
    ap.add_argument("--val-cases", type=int, default=16)
    ap.add_argument("--val-points", type=int, default=200_000)
    ap.add_argument("--final-val-cases", type=int, default=0, help="0 = all")
    ap.add_argument("--n-train", type=int, default=0, help="0 = all staged training samples")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=1, help="samples per optimizer step (mean gradient)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nc", type=int, default=32768, help="context points per step")
    ap.add_argument("--nq", type=int, default=16384, help="query points per step")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--vox", type=int, nargs=3, default=[192, 96, 96])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--geo", type=int, default=1)
    ap.add_argument("--attn", type=int, default=1)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--anchors", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=3, help="anchor-attention blocks")
    ap.add_argument(
        "--lat-gate",
        type=int,
        default=0,
        help="attention decoder: 1 = lattice read as a zero-initialised residual, 2 = learned per-query gate, 3 = per-channel gate that also reads the lattice value",
    )
    ap.add_argument(
        "--gate-hold-min",
        type=float,
        default=0.0,
        help="staged training: lattice path held shut for the first N train-minutes",
    )
    ap.add_argument("--use-latent", type=int, default=1)
    ap.add_argument(
        "--cond-q",
        type=int,
        default=0,
        help="1 = angle-of-attack condition also fed to the decoder at every query (latsurf_c.py)",
    )
    ap.add_argument(
        "--normals",
        type=int,
        default=0,
        help="1 = feed estimated surface normals (data/normals, est_normals.py) to the model",
    )
    ap.add_argument(
        "--knn",
        default="torch",
        choices=["torch", "cuda", "warp"],
        help="neighbour search in the local-geometry step",
    )
    ap.add_argument(
        "--gpu-dir",
        default=os.path.join(os.path.dirname(__file__), "../../gpu"),
        help="folder holding knn_ops.py and csrc/",
    )
    ap.add_argument("--slices", type=int, default=512)
    ap.add_argument("--session-steps", type=int, default=0, help="test only: stop after N steps")
    a = ap.parse_args()
    dev = torch.device("cuda")
    rdir = f"{a.out}/{a.run}"
    os.makedirs(rdir, exist_ok=True)
    sub = json.load(open(f"{a.data}/subset.json"))
    have = lambda s: os.path.exists(f"{a.data}/samples/{s}.npy")
    assert not set(sub["train"]) & set(sub["val"])
    tr_stems, va_stems = [s for s in sub["train"] if have(s)], [s for s in sub["val"] if have(s)]
    t0 = time.time()
    train, val = Data(a.data, tr_stems, a.n_train, a.normals), Data(a.data, va_stems, 0, a.normals)
    st = train.stats()
    arm = Arm(a, dev)
    nparam = sum(p.numel() for p in arm.model.parameters())
    log(
        json.dumps(
            dict(
                run=a.run,
                arm=a.arm,
                params=nparam,
                latent_numbers=arm.latent,
                n_train=len(train.x),
                n_val=len(val.x),
                stats=st,
                load_s=round(time.time() - t0),
            )
        )
    )
    json.dump(
        dict(
            args=vars(a),
            params=nparam,
            latent_numbers=arm.latent,
            n_train=len(train.x),
            n_val=len(val.x),
            stats=st,
            train_stems=train.stems,
            val_stems=val.stems,
        ),
        open(f"{rdir}/config.json", "w"),
        indent=1,
    )
    opt = torch.optim.AdamW(arm.model.parameters(), lr=a.lr, weight_decay=1e-4)
    ema = torch.optim.swa_utils.AveragedModel(
        arm.model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
    )
    S = dict(step=0, train_sec=0.0, next_val=a.val_min * 60, next_ckpt=a.ckpt_min * 60, best=1e9)
    if os.path.exists(f"{rdir}/last.pt"):
        ck = torch.load(f"{rdir}/last.pt", map_location=dev, weights_only=False)
        arm.model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        S = ck["S"]
        log(f"resumed at step {S['step']} train_sec {S['train_sec']:.0f}")
    gen = torch.Generator().manual_seed(a.seed * 1000 + S["step"])
    budget, warm = a.budget_min * 60, 500

    def save(name="last.pt"):
        torch.save(
            dict(model=arm.model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), S=S, stats=st),
            f"{rdir}/{name}.tmp",
        )
        os.replace(f"{rdir}/{name}.tmp", f"{rdir}/{name}")

    def do_val(n_cases, n_pts, tag):
        v, rows = validate(arm, ema.module, val, st, n_cases, n_pts, dev)
        v.update(
            step=S["step"],
            train_min=round(S["train_sec"] / 60, 1),
            wall_min=round((time.time() - t0) / 60, 1),
        )
        mm = getattr(ema.module, "model", ema.module)
        for kk in (
            "gstat_ratio",
            "gstat_gate",
        ):  # learned lattice gate (last validation chunk): share of the query embedding, mean gate
            if hasattr(mm, kk):
                v[kk] = round(float(getattr(mm, kk)), 4)
        log(tag, json.dumps(v))
        return v, rows

    arm.model.train()
    while S["train_sec"] < budget:
        lr = (
            a.lr
            * min(1.0, (S["step"] + 1) / warm)
            * (0.5 * (1 + math.cos(math.pi * min(1.0, S["train_sec"] / budget))) * 0.99 + 0.01)
        )
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if a.gate_hold_min:
            hold = S["train_sec"] < a.gate_hold_min * 60
            arm.model.gate_hold = hold
            getattr(ema.module, "model", ema.module).gate_hold = hold
        for _ in range(
            a.accum
        ):  # --accum N: one optimizer step on the mean gradient of N samples (N = 1: as before)
            k = int(torch.randint(0, len(train.x), (1,), generator=gen))
            x = train.x[k]
            idx = torch.randint(0, len(x), (a.nc + a.nq,), generator=gen)
            rows = x[idx].pin_memory()
            torch.cuda.synchronize()
            t = time.perf_counter()
            pos, y = split_xy(rows, st, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = arm.forward(arm.model, pos[: a.nc], cond_of(train.stems[k], dev), pos[a.nc :], a.chunk)
            loss = loss_fn(pred.float(), y[a.nc :])
            (loss / a.accum).backward()
            torch.cuda.synchronize()
            S["train_sec"] += time.perf_counter() - t
        t = time.perf_counter()
        gn = torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 10.0)
        opt.step()
        ema.update_parameters(arm.model)
        torch.cuda.synchronize()
        S["train_sec"] += time.perf_counter() - t
        S["step"] += 1
        if S["step"] % 200 == 0 or S["step"] <= 3:
            log(
                "step",
                json.dumps(
                    dict(
                        step=S["step"],
                        loss=round(float(loss), 5),
                        gnorm=round(float(gn), 3),
                        lr=round(lr, 6),
                        ms=round(1e3 * S["train_sec"] / S["step"], 1),
                        train_sec=round(S["train_sec"], 1),
                        peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    )
                ),
            )
        if a.session_steps and S["step"] >= a.session_steps:
            do_val(2, 50_000, "VAL")
            log("SESSION_STOP")
            return
        if S["train_sec"] >= S["next_val"]:
            S["next_val"] += a.val_min * 60
            v, _ = do_val(a.val_cases, a.val_points, "VAL")
            if v["score"] < S["best"]:
                S["best"] = v["score"]
                save("best.pt")
        if S["train_sec"] >= S["next_ckpt"]:
            S["next_ckpt"] += a.ckpt_min * 60
            save()
    save()
    v, rows = do_val(a.final_val_cases, 0, "FINAL")
    json.dump(
        dict(
            final=v,
            per_case=rows,
            steps=S["step"],
            train_min=S["train_sec"] / 60,
            wall_min=(time.time() - t0) / 60,
            params=nparam,
            latent_numbers=arm.latent,
        ),
        open(f"{rdir}/final_val.json", "w"),
        indent=1,
    )
    log("DONE")


if __name__ == "__main__":
    main()
