"""Matched-budget SuperWing matrix: AeroJEPA arms vs PhysicsNeMo Transolver /
GeoTransolver / Transolver++ (one run = one GPU, resumable).

    python wings.py --run ls4_final --out runs

Paper procedure followed for AeroJEPA (arXiv 2605.05586):
  App. C.6: "The primary models are trained end to end with latent-matching and
    reconstruction weights λℓ= 1.0 and λr = 1.0, and SIGReg weight λs = 0.001."
    "Network weights are optimized using AdamW with gradient clipping."
  Table 3 (SuperWing): Nc = Nt = Nq = 8,192; M = 512; d = 128; depth 6; AdamW;
    LR 1e-3; "Cosine Warmup"; weight decay 1e-3; grad clip 10.0; 200 epochs.
  Sec. 2: "A reconstruction-only alternative removes the target encoder and
    latent matching and trains the geometry-conditioned path using field
    reconstruction as its supervision."
  Sec. 3.3: "All methods process the complete 32,768-point field in one pass."
Metric (AeroJEPA SuperWing protocol): per_case_field_metrics rel_l2 =
  ||pred-true|| / ||true|| per channel per case (physical units), then the
  mean over cases. The SuperWing dataset paper (arXiv 2512.14397) divides by
  the channel range instead; that metric is never computed here.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

# torch 2.13 routes some eager bmm (PhysicsAttention slice aggregation) to Triton
# kernels whose launcher needs a host C compiler, which this box lacks. Disable the
# Triton overrides for ALL runs (cuBLAS path, the pre-2.13 default) -> matched.
try:
    from torch._native import registry as _nr

    _nr.deregister_op_overrides(disable_dsl_names="triton")
except Exception as _e:  # noqa: BLE001
    print("WARN could not deregister triton overrides:", _e)

R = os.environ.get("PNM_RECIPE", "/content/superwing/physicsnemo/examples/cfd/external_aerodynamics/aerojepa")
DATA = os.environ.get("SUPERWING_DATA", "/content/superwing/data/SuperWing_Dataset")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
sys.path.insert(0, HERE)
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message=".*physicsnemo.experimental.*")
from hydra import compose, initialize_config_dir  # noqa: E402
import hydra  # noqa: E402

import train as T  # noqa: E402  (recipe helpers)
from inference import _predict_one_case  # noqa: E402
from physicsnemo.experimental.models.aerojepa import TokenSet  # noqa: E402
from src.datapipes.superwing import (  # noqa: E402
    SUPERWING_GRID_SHAPE,
    SuperWingDataset,
    superwing_collate,
)
from src.losses import build_recon_loss_from_config, build_sigreg_from_config  # noqa: E402
from src.postprocessing.superwing_metrics import per_case_field_metrics  # noqa: E402
from src.training import ExponentialMovingAverage, build_lr_scheduler  # noqa: E402
from src.training.builders import linear_warmup_weight  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from src.training.runtime import get_autocast_context, move_batch_to_device  # noqa: E402
from src.visualization import denormalize_field  # noqa: E402

import sigreg_probe  # noqa: E402

CHANNELS = ("Cp", "Cf_tau", "Cf_z")  # dataset channel order
PAPER_SIZE = [  # Table 3 size on top of the tutorial config (13.2 M params)
    "data.surface_points=8192",
    "data.target_encoder_points=8192",
    "data.query_points=8192",
    "model.trunk.context_encoder.num_layers=6",
    "model.trunk.target_encoder.num_layers=6",
    "model.trunk.decoder.num_layers=6",
    "model.predictor.depth=6",
]
# 2,048 FPS centres, each still pooling its 16 nearest of the 8,192 points (clusters overlap ~4x)
TOK4 = [f"model.trunk.{e}.max_point_tokens=2048" for e in ("context_encoder", "target_encoder")]
# width 128 -> 256 (head dim 32 kept: 8 heads): ~4x parameters at 512 tokens
WIDE = [
    f"model.trunk.{e}.{k}"
    for e in ("context_encoder", "target_encoder")
    for k in ("token_dim=256", "num_heads=8")
] + [
    "model.trunk.decoder.token_dim=256",
    "model.trunk.decoder.hidden_dim=256",
    "model.trunk.decoder.cross_attention_heads=8",
    "model.predictor.token_dim=256",
    "model.predictor.hidden_dim=256",
    "model.predictor.num_heads=8",
]
AJ = dict(kind="aerojepa", opt=dict(lr=1e-3, weight_decay=1e-3, betas=(0.9, 0.95)))
BL_OPT = dict(
    lr=1e-3, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8
)  # transformer_models training/base.yaml
RUNS = {
    "aj_sig0": dict(AJ, lam_s=0.0),
    "aj_sig0.001": dict(AJ, lam_s=1e-3),  # = paper AeroJEPA (App. C.6)
    "aj_sig0.01": dict(AJ, lam_s=1e-2),
    "aj_sig0.1": dict(AJ, lam_s=1e-1),
    "aj_sig_dual": dict(AJ, lam_s=1e-3, dual=True),
    "aj_recon": dict(AJ, lam_s=0.0, recon_only=True),
    # architecture arms = aj_sig0.001 + ONE change (aj_arms.py); aj_all = pool+tok4+global+msdec
    "aj_pool": dict(AJ, lam_s=1e-3, arms=["pool"]),
    "aj_tok4": dict(AJ, lam_s=1e-3 * 512 / 2048, ov=TOK4),  # statistic scales with token count
    "aj_wide": dict(AJ, lam_s=1e-3, ov=WIDE),
    "aj_global": dict(AJ, lam_s=1e-3, arms=["global"]),
    "aj_msdec": dict(AJ, lam_s=1e-3, arms=["msdec"]),
    "aj_all": dict(AJ, lam_s=1e-3 * 512 / 2048, ov=TOK4, arms=["pool", "global", "msdec"]),
    # transolver_surface.yaml + model/transolver.yaml; only in/out dims adapted
    "transolver": dict(
        kind="transolver",
        opt=BL_OPT,
        model=dict(
            _target_="physicsnemo.models.transolver.Transolver",
            functional_dim=2,
            out_dim=3,
            embedding_dim=3,
            n_layers=8,
            n_hidden=256,
            dropout=0.0,
            n_head=8,
            act="gelu",
            mlp_ratio=2,
            slice_num=512,
            unified_pos=False,
            ref=8,
            structured_shape=None,
            use_te=False,
            time_input=False,
            plus=False,
        ),
    ),
    "transolver_pp": dict(
        kind="transolver",
        opt=BL_OPT,
        model=dict(
            _target_="physicsnemo.models.transolver.Transolver",
            functional_dim=2,
            out_dim=3,
            embedding_dim=3,
            n_layers=8,
            n_hidden=256,
            dropout=0.0,
            n_head=8,
            act="gelu",
            mlp_ratio=2,
            slice_num=512,
            unified_pos=False,
            ref=8,
            structured_shape=None,
            use_te=False,
            time_input=False,
            plus=True,
        ),
    ),
    # geotransolver_surface.yaml over model/geotransolver.yaml; functional_dim 6->3 (no normals)
    "geotransolver": dict(
        kind="geotransolver",
        opt=BL_OPT,
        model=dict(
            _target_="physicsnemo.models.geotransolver.GeoTransolver",
            functional_dim=3,
            global_dim=2,
            geometry_dim=3,
            out_dim=3,
            n_layers=20,
            n_hidden=256,
            dropout=0.0,
            n_head=8,
            act="gelu",
            mlp_ratio=2,
            slice_num=128,
            use_te=False,
            plus=False,
            include_local_features=True,
            radii=[0.01, 0.05, 0.25, 1.0, 2.5, 5.0],
            neighbors_in_radius=[4, 8, 16, 64, 128, 256],
            n_hidden_local=32,
            concrete_dropout=False,
            activation_checkpointing=False,
        ),
    ),
}
LS_OPT = dict(lr=1e-3, weight_decay=1e-3, betas=(0.9, 0.95))  # the AeroJEPA arm's optimiser settings
RUNS.update(
    {
        "ls3_lat_cq": dict(kind="latsurf", opt=LS_OPT, ls=dict(vox=(96, 96, 96), geo=0, attn=0, cond_q=1)),
        "ls3_nolat_cq": dict(
            kind="latsurf", opt=LS_OPT, ls=dict(vox=(96, 96, 96), geo=1, attn=1, use_latent=0, cond_q=1)
        ),
        "ls3_fuse_cq": dict(
            kind="latsurf", opt=LS_OPT, ls=dict(vox=(96, 96, 96), geo=1, attn=1, lat_gate=4, cond_q=1)
        ),
        "ls3_stage_cq": dict(
            kind="latsurf",
            opt=LS_OPT,
            hold_frac=0.25,
            ls=dict(vox=(96, 96, 96), geo=1, attn=1, lat_gate=4, cond_q=1),
        ),
    }
)
RUNS.update(
    {
        "ls4_final": dict(
            kind="latsurf",
            opt=LS_OPT,
            ov=["data.surface_points=32768"],
            ls=dict(vox=(96, 96, 96), geo=1, attn=1, lat_gate=4, cond_q=1, blocks=6),
        ),
        "ls4_b6": dict(
            kind="latsurf",
            opt=LS_OPT,
            ls=dict(vox=(96, 96, 96), geo=1, attn=1, lat_gate=4, cond_q=1, blocks=6),
        ),
    }
)
VIRT_EPOCHS = 200.0  # schedule fractions are expressed as recipe epochs / 200


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------- data
def make_ds(split, cfg_data, open_test=False, eval_mode=False):
    if split == "test" and not open_test:
        raise SystemExit("refusing to load the test split without --open-test")
    return SuperWingDataset(
        root_dir=DATA,
        split=split,
        split_manifest_path=f"{DATA}/split_by_geometry.json",
        normalization_stats_path=f"{DATA}/normalization_stats_train.json",
        surface_points=int(cfg_data.surface_points),
        target_encoder_points=int(cfg_data.target_encoder_points),
        query_points=int(cfg_data.query_points),
        eval_full_grid_query=True,
        return_origingeom=False,
        return_full_fields=eval_mode,
        deterministic_sampling=eval_mode,
        normalize_xyz=True,
    )


class OffsetSampler(torch.utils.data.Sampler):
    def __init__(self, idx):
        self.idx = list(idx)

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


def epoch_loader(ds, epoch, offset, seed, workers):
    g = np.random.default_rng(seed * 100003 + epoch)
    perm = g.permutation(len(ds))[offset:]
    kw = dict(prefetch_factor=4, persistent_workers=False) if workers > 0 else {}
    return torch.utils.data.DataLoader(
        ds,
        batch_size=1,
        sampler=OffsetSampler(perm.tolist()),
        num_workers=workers,
        collate_fn=superwing_collate,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=lambda w: np.random.seed((seed * 7919 + epoch * 131 + offset + w) % 2**32),
        **kw,
    )


# ----------------------------------------------------------------- models
def build(run, device):
    spec = RUNS[run]
    with initialize_config_dir(config_dir=R + "/conf", version_base=None):
        cfg = compose(config_name="config", overrides=[f"data.path={DATA}"] + PAPER_SIZE + spec.get("ov", []))
    loss_cfg = copy.deepcopy(cfg.training.loss)
    loss_cfg.recon.weight, loss_cfg.latent.weight = 1.0, 1.0  # λr, λℓ (App. C.6)
    loss_cfg.sigreg.weight = float(spec.get("lam_s", 0.0))
    if spec.get("recon_only"):
        loss_cfg.latent.weight = 0.0
    if spec["kind"] == "aerojepa":
        model = hydra.utils.instantiate(cfg.model)
        if spec.get("arms"):
            import aj_arms

            aj_arms.apply_arms(model, spec["arms"])
    elif spec["kind"] == "latsurf":
        import latsurf

        if (
            os.environ.get("LS_KNN", "warp") != "torch"
        ):  # exact k-nearest search on the GPU (gpu/knn_ops.py); needed at 131,072 input points
            sys.path.insert(0, os.path.join(HERE, "../../gpu"))
            from knn_ops import knn as _knn

            latsurf.LatSurf.knn_fn = staticmethod(
                lambda p, q, k: _knn(p, q, k, os.environ.get("LS_KNN", "warp"))
            )
        latsurf.BOX = torch.tensor([[-1.05, 1.05]] * 3)  # SuperWing normalize_xyz coordinates
        model = latsurf.LatSurf(stride=4, d=16, width=64, out_dim=3, k=16, anchors=1024, **spec["ls"])
        model.gate_hold = bool(spec.get("hold_frac"))
    else:
        model = hydra.utils.instantiate(spec["model"])
    model = model.to(device)
    trainable = [
        p
        for n, p in model.named_parameters()
        if not (spec.get("recon_only") and n.startswith("trunk.target_encoder."))
    ]
    if spec.get("recon_only"):
        for n, p in model.named_parameters():
            if n.startswith("trunk.target_encoder."):
                p.requires_grad_(False)
    recon = build_recon_loss_from_config(cfg.training.loss.recon)
    sig = build_sigreg_from_config(cfg.training.loss.sigreg)
    sigc = build_sigreg_from_config(cfg.training.loss.sigreg_context)
    return cfg, spec, loss_cfg, model, trainable, (recon, sig, sigc)


def aj_forward(model, s, recon_only):
    """Returns pred_field, pred_features, context_tokens, target_tokens (None for recon)."""
    if not recon_only:
        pf, pfeat, ctx, tgt, _, _ = T._forward_sample(model, s, run_reconstruction=True)
        return pf, pfeat, ctx, tgt
    # Reconstruction-only (paper Sec. 2): target transformer NOT run. Predictor
    # query positions = FPS tokenization of target_surface_pos (positions only,
    # parameter-free) -- the recipe's own inference path
    # (inference._predict_one_case: build_target_token_coords).
    ctx, cond = model.encode_geometry(
        context_pos=s["context_pos"], context_feat=s["context_feat"], gen_params=s["gen_params"]
    )
    coords = model.build_target_token_coords(point_positions=s["target_surface_pos"])
    pfeat = model.predict_field_tokens(
        context_tokens=ctx, target_positions=coords, conditions=s["gen_params"].unsqueeze(0)
    )
    if pfeat.ndim == 3 and int(pfeat.shape[0]) == 1:
        pfeat = pfeat[0]
    toks = TokenSet(
        features=pfeat,
        coords=coords,
        global_token=None,
        mask=torch.ones(int(coords.shape[0]), dtype=torch.bool, device=coords.device),
    )
    pf = model.decode_field(
        target_tokens=toks, cond_global=cond, query_pos=s["query_pos"], query_sdf=s["query_sdf"]
    )
    return pf, pfeat, ctx, None


def bl_forward(model, kind, s, pos):
    """Baselines: normalized xyz (no normals); (aoa, mach) standardized.
    Transolver: broadcast per point as fx (functional_dim 2, as in the
    transformer_models Transolver path). GeoTransolver: global_embedding
    (1,1,2); geometry = context_pos (the 8,192 points AeroJEPA's context
    encoder sees)."""
    if kind == "latsurf":
        gp = s["gen_params"].reshape(-1).float()
        cond = torch.cat([gp, gp.new_zeros(3 - gp.numel())])
        cp = s["context_pos"].float()
        return model(cp, torch.zeros_like(cp), cond, pos.float(), torch.zeros_like(pos.float()), chunk=16384)
    x = pos.unsqueeze(0)
    g = s["gen_params"].reshape(1, 1, -1)
    if kind == "transolver":
        out = model(fx=g.expand(1, x.shape[1], g.shape[-1]), embedding=x)
    else:
        out = model(
            local_embedding=x, local_positions=x, global_embedding=g, geometry=s["context_pos"].unsqueeze(0)
        )
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out[0]


def term_weights(spec, loss_cfg, step, total, lam_dual):
    ep = VIRT_EPOCHS * step / max(1, total)  # recipe 5/200-epoch warmups -> 2.5% of steps
    tw = T._compute_term_weights(ep, loss_cfg, None)
    if spec.get("dual"):  # same warmup factor as the fixed arms, times the dual λs
        tw["sigreg"] = linear_warmup_weight(1.0, loss_cfg.sigreg.warmup_epochs, ep) * lam_dual
    return tw


def train_loss(model, spec, loss_cfg, fns, s, tw, probe=False):
    recon_fn, sig_fn, sigc_fn = fns
    if spec["kind"] == "aerojepa":
        pf, pfeat, ctx, tgt = aj_forward(model, s, spec.get("recon_only", False))
        if spec.get("recon_only"):
            rec = recon_fn(pf, s["query_target"])
            loss, parts = tw["recon"] * rec, {"recon": rec.detach()}
            diag = None
            if probe:  # tokens the decoder reads = predictor output tokens
                diag = sigreg_probe.sigreg_diagnostics(pfeat, rec, sig_fn, 0.0, tw["recon"])
                diag["tokens"] = "predictor_output"
            return loss, parts, diag
        loss, parts = T._compute_total_loss(
            pred_field=pf,
            query_target=s["query_target"],
            pred_features=pfeat,
            context_tokens=ctx,
            target_tokens=tgt,
            recon_loss_fn=recon_fn,
            sigreg_loss_fn=sig_fn,
            sigreg_context_loss_fn=sigc_fn,
            loss_cfg=loss_cfg,
            term_weights=tw,
        )
        parts["tok_shape"] = tuple(tgt.features.shape)
        diag = None
        if probe:
            rec = recon_fn(pf, s["query_target"])
            from src.losses import compute_latent_loss

            lat = compute_latent_loss(
                pfeat.unsqueeze(0),
                tgt.features.unsqueeze(0),
                mse_weight=float(loss_cfg.latent.mse_weight),
                cosine_weight=float(loss_cfg.latent.cosine_weight),
            )
            diag = sigreg_probe.sigreg_diagnostics(
                tgt.features,
                rec,
                sig_fn,
                tw["sigreg"],
                tw["recon"],
                mask=tgt.mask,
                extra_losses={"latent": (lat, tw["latent"])},
            )
            diag["tokens"] = "target_encoder_output"
        return loss, parts, diag
    pred = bl_forward(model, spec["kind"], s, s["query_pos"])
    rec = recon_fn(pred, s["query_target"])
    return tw["recon"] * rec, {"recon": rec.detach()}, None


# ----------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, spec, ds, idx, device, precision, stats):
    """Full 32,768-point field in one pass; rel-L2 in physical units via the
    recipe's per_case_field_metrics (AeroJEPA protocol, NOT the range-normalized
    SuperWing-paper metric)."""
    model.eval()
    H, W = SUPERWING_GRID_SHAPE
    mean = np.asarray(stats["target_mean"], np.float32)
    std = np.asarray(stats["target_std"], np.float32)
    rels = []
    for i in idx:
        b = move_batch_to_device(superwing_collate([ds[int(i)]]), device)
        s = T._slice_batch_sample(b, 0)
        if spec["kind"] == "aerojepa":
            pred = _predict_one_case(
                model=model, sample=s, device=device, precision=precision, chunk_size=H * W
            )
        else:
            with get_autocast_context(device, precision):
                pred = bl_forward(model, spec["kind"], s, s["query_pos"])
        p = pred.float().cpu().numpy().reshape(H, W, -1).transpose(2, 0, 1)
        p = denormalize_field(p, target_mean=mean, target_std=std)
        t = s["target_full"].float().cpu().numpy()
        rels.append(per_case_field_metrics(pred=p[None], target=t[None])["rel_l2"][0])
    model.train()
    r = np.stack(rels).mean(0)
    out = {c: float(r[k]) for k, c in enumerate(CHANNELS)}
    out["mean3"] = float(r.mean())
    out["n_cases"] = len(idx)
    return out


# ----------------------------------------------------------------- ckpt
def rng_state():
    return dict(
        py=random.getstate(),
        np=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def set_rng(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def flops(model, spec, loss_cfg, fns, ds_tr, ds_val, device, precision):
    from torch.utils.flop_counter import FlopCounterMode

    s = T._slice_batch_sample(move_batch_to_device(superwing_collate([ds_tr[0]]), device), 0)
    tw = T._compute_term_weights(VIRT_EPOCHS, loss_cfg, None)  # all terms on
    fc = FlopCounterMode(display=False)
    with fc:
        loss, _, _ = train_loss(model, spec, loss_cfg, fns, s, tw)
        loss.backward()
    model.zero_grad(set_to_none=True)
    tr = fc.get_total_flops()
    sv = T._slice_batch_sample(move_batch_to_device(superwing_collate([ds_val[0]]), device), 0)
    fc2 = FlopCounterMode(display=False)
    model.eval()
    with fc2, torch.no_grad():
        if spec["kind"] == "aerojepa":
            _predict_one_case(
                model=model,
                sample=sv,
                device=device,
                precision="fp32",
                chunk_size=int(sv["query_pos"].shape[0]),
            )
        else:
            bl_forward(model, spec["kind"], sv, sv["query_pos"])
    model.train()
    return tr / 1e12, fc2.get_total_flops() / 1e12, int(sv["query_pos"].shape[0])


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=sorted(RUNS))
    ap.add_argument("--out", default="/content/superwing/matrix/runs")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    ap.add_argument("--budget-h", type=float, default=float(os.environ.get("BUDGET_H", 2.5)))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", 0)) or None)
    ap.add_argument("--calib", default="20,120", help="calibration window (steps)")
    ap.add_argument("--ckpt-min", type=float, default=float(os.environ.get("CKPT_MIN", 10)))
    ap.add_argument("--val-min", type=float, default=float(os.environ.get("VAL_MIN", 20)))
    ap.add_argument("--val-cases", type=int, default=int(os.environ.get("VAL_CASES", 64)))
    ap.add_argument(
        "--final-val-cases",
        type=int,
        default=int(os.environ.get("FINAL_VAL_CASES", 0)),
        help="0 = all 2,931 val cases",
    )
    ap.add_argument(
        "--session-steps",
        type=int,
        default=int(os.environ.get("SESSION_STEPS", 0)),
        help="test only: stop this session after N steps (no final eval)",
    )
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NUM_WORKERS", 6)))
    ap.add_argument("--precision", default=os.environ.get("PRECISION", "bf16"))
    ap.add_argument("--diag-every", type=int, default=100)
    ap.add_argument("--dual-eta", type=float, default=float(os.environ.get("DUAL_ETA", 1e-4)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flops", action="store_true", help="params + FLOPs JSON only (CPU ok)")
    ap.add_argument("--probe-ckpt", default=None, help="load ckpt, one train batch, print probe dict")
    ap.add_argument("--open-test", action="store_true", help="never used in this matrix")
    a = ap.parse_args()
    if a.open_test:
        raise SystemExit("--open-test is disabled for the matrix (validation only)")
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 6)))
    device = torch.device(a.device)
    rdir = os.path.join(a.out, a.run)
    os.makedirs(rdir, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg, spec, loss_cfg, model, trainable, fns = build(a.run, device)
    n_params = sum(p.numel() for p in trainable)
    ds_tr = make_ds("train", cfg.data)
    ds_val = make_ds("val", cfg.data, eval_mode=True)
    stats = json.load(open(f"{DATA}/normalization_stats_train.json"))
    assert len(ds_tr) == 23054 and len(ds_val) == 2931, (len(ds_tr), len(ds_val))

    if a.flops:
        tr, inf, nq = flops(model, spec, loss_cfg, fns, ds_tr, ds_val, device, a.precision)
        res = dict(
            run=a.run,
            params=n_params,
            params_M=round(n_params / 1e6, 3),
            train_TFLOP_step=round(tr, 4),
            infer_TFLOP=round(inf, 4),
            infer_points=nq,
            train_points=int(cfg.data.query_points),
        )
        print(json.dumps(res))
        write_json(res, os.path.join(rdir, "flops.json"))
        return
    opt = torch.optim.AdamW(trainable, **spec["opt"])
    ema = ExponentialMovingAverage(model, decay=0.999)
    if a.probe_ckpt:
        ck = torch.load(a.probe_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        s = T._slice_batch_sample(move_batch_to_device(superwing_collate([ds_tr[0]]), device), 0)
        tw = term_weights(spec, loss_cfg, ck["step"], ck["total_steps"], ck["dual"]["lam"])
        with get_autocast_context(device, a.precision):
            _, _, d = train_loss(model, spec, loss_cfg, fns, s, tw, probe=True)
        print(json.dumps(d))
        return

    ck_last = os.path.join(rdir, "last.pt")
    st = dict(
        step=0,
        total_steps=None,
        train_sec=0.0,
        epoch=0,
        offset=0,
        best=None,
        val_hist=[],
        last_val_sec=0.0,
        calib=None,
        dual=dict(lam=float(spec.get("lam_s", 0.0)), eta=a.dual_eta, log=[], sref=dict(mean=0.0, count=0)),
    )
    resumed = os.path.exists(ck_last)
    if resumed:
        ck = torch.load(ck_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        set_rng(ck["rng"])
        log(
            f"RESUME step={st['step']} total={st['total_steps']} train_sec={st['train_sec']:.3f} "
            f"epoch={st['epoch']} offset={st['offset']} lam_s={st['dual']['lam']:.6g} "
            f"sref={st['dual']['sref']}"
        )
    sref = sigreg_probe.RunningReference(**st["dual"]["sref"])

    def one_step(s, step, total, probe=False):
        tw = term_weights(spec, loss_cfg, step, total, st["dual"]["lam"])
        with get_autocast_context(device, a.precision):
            loss, parts, diag = train_loss(model, spec, loss_cfg, fns, s, tw, probe=probe)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        opt.step()
        return loss, parts, tw, diag, gn

    # --- calibration on first launch: measure step time, then restore init state
    if st["total_steps"] is None:
        if a.steps:
            st["total_steps"] = int(a.steps)
            st["calib"] = dict(mode="STEPS override", steps=int(a.steps))
        else:
            c0, c1 = (int(x) for x in a.calib.split(","))
            init = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), rng_state())
            sched0 = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 1000))
            times = []
            it = iter(epoch_loader(ds_tr, 10**6, 0, a.seed, a.workers))
            for k in range(c1):
                t0 = time.perf_counter()
                s = T._slice_batch_sample(move_batch_to_device(next(it), device), 0)
                one_step(s, k, 10**6)
                sched0.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if k >= c0:
                    times.append(time.perf_counter() - t0)
            del it
            ms = 1e3 * float(np.median(times))
            total = int(a.budget_h * 3600 / (ms / 1e3))
            model.load_state_dict(init[0])
            opt.load_state_dict(init[1])
            set_rng(init[2])
            ema = ExponentialMovingAverage(model, decay=0.999)
            st["total_steps"] = total
            st["calib"] = dict(
                mode="measured",
                window=[c0, c1],
                median_ms=ms,
                mean_ms=1e3 * float(np.mean(times)),
                budget_h=a.budget_h,
            )
            log(f"CALIB median {ms:.1f} ms/step -> total_steps={total}")
    total = st["total_steps"]
    warm = max(1, int(round(0.01 * total)))  # recipe 2/200 epochs
    sched = build_lr_scheduler(
        opt, name="warmup_cosine", epochs=1, steps_per_epoch=total, warmup_steps=warm, min_lr_ratio=0.05
    )
    if resumed:
        sched.load_state_dict(ck["sched"])
    budget = a.budget_h * 3600.0
    conf = dict(
        run=a.run,
        spec={k: v for k, v in spec.items()},
        params=n_params,
        total_steps=total,
        warmup_steps=warm,
        schedule="linear warmup 1% + half-cosine to 0.05x (recipe build_lr_scheduler)",
        loss_warmups="recipe 5/200 epochs -> 2.5% of total_steps (latent, sigreg)",
        loss=OmegaConf.to_container(loss_cfg),
        batch_size=1,
        points_per_step=int(cfg.data.query_points),
        precision=a.precision,
        ema=0.999,
        grad_clip=10.0,
        budget_h=a.budget_h,
        calib=st["calib"],
        dual_eta=a.dual_eta if spec.get("dual") else None,
        workers=a.workers,
        val=dict(
            subset_cases=a.val_cases,
            every_train_min=a.val_min,
            seed=0,
            metric="per_case_field_metrics rel_l2 (physical units), mean over cases",
        ),
        device=str(device),
        torch=torch.__version__,
    )
    write_json(conf, os.path.join(rdir, "config.json"))
    val_sub = np.random.default_rng(0).choice(len(ds_val), size=min(a.val_cases, len(ds_val)), replace=False)
    diag_f = open(os.path.join(rdir, "diag.jsonl"), "a")
    log_f = open(os.path.join(rdir, "train.jsonl"), "a")
    last_ck = time.time()
    session_steps = 0
    stop = False

    def save(path_last=True, best=False):
        obj = dict(
            model=model.state_dict(),
            ema=ema.shadow,
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            rng=rng_state(),
            run=a.run,
            state=dict(st, dual=dict(st["dual"], sref=sref.state_dict())),
            step=st["step"],
            total_steps=total,
            dual=st["dual"],
        )
        if path_last:
            atomic_save(obj, ck_last)
        if best:
            atomic_save(obj, os.path.join(rdir, "best.pt"))

    def do_val():
        ema.apply_to(model)
        v = evaluate(model, spec, ds_val, val_sub, device, a.precision, stats)
        ema.restore(model)
        v.update(step=st["step"], train_sec=round(st["train_sec"], 1))
        st["val_hist"].append(v)
        isbest = st["best"] is None or v["mean3"] < st["best"]["mean3"]
        if isbest:
            st["best"] = v
        st["last_val_sec"] = st["train_sec"]
        log("VAL", json.dumps(v), "best" if isbest else "")
        return isbest

    while not stop:
        loader = epoch_loader(ds_tr, st["epoch"], st["offset"], a.seed, a.workers)
        for b in loader:
            if st["step"] >= total or st["train_sec"] >= budget:
                stop = True
                break
            t0 = time.perf_counter()
            s = T._slice_batch_sample(move_batch_to_device(b, device), 0)
            probe = (spec["kind"] == "aerojepa") and st["step"] % a.diag_every == 0
            loss, parts, tw, diag, gn = one_step(s, st["step"], total, probe)
            sched.step()
            ema.update(model)
            if spec.get("dual"):
                # GECO-style dual ascent on log λs; S = this step's SIGReg statistic on
                # target tokens, S_ref = running mean over fresh N(0,I) draws shaped alike.
                with torch.no_grad(), get_autocast_context(device, a.precision):
                    sr = sref.update(fns[1], torch.empty(parts["tok_shape"], device=device), None, 1)
                S = float(parts["sigreg"])
                in_warm = st["step"] < 0.025 * total  # SIGReg weight warmup window
                if not (in_warm and os.environ.get("DUAL_HOLD_WARMUP", "0") == "1"):
                    lam = math.exp(math.log(st["dual"]["lam"]) + a.dual_eta * (S - sr))
                    st["dual"]["lam"] = min(1.0, max(1e-5, lam))
                if st["step"] % a.diag_every == 0:
                    st["dual"]["log"].append([st["step"], S, sr, st["dual"]["lam"]])
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            st["train_sec"] += dt
            st["step"] += 1
            if spec.get(
                "hold_frac"
            ):  # staged training: lattice path shut for the first hold_frac of the steps
                model.gate_hold = st["step"] < spec["hold_frac"] * total
            st["offset"] += 1
            session_steps += 1
            if diag is not None:
                diag.update(
                    step=st["step"] - 1,
                    lam_s_eff=tw.get("sigreg", 0.0),
                    lam_s_base=st["dual"]["lam"] if spec.get("dual") else spec.get("lam_s"),
                    step_ms_with_probe=1e3 * dt,
                )
                diag_f.write(json.dumps(diag) + "\n")
                diag_f.flush()
            if st["step"] % 50 == 0 or session_steps <= 3:
                rec = {k: float(v) for k, v in parts.items() if torch.is_tensor(v) and v.numel() == 1}
                rec.update(
                    step=st["step"],
                    loss=float(loss),
                    gnorm=float(gn),
                    lr=sched.get_last_lr()[0],
                    ms=1e3 * dt,
                    train_sec=round(st["train_sec"], 2),
                    w={k: float(v) for k, v in tw.items()},
                    lam_dual=st["dual"]["lam"],
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if st["step"] % 500 == 0 or session_steps <= 3:
                    log(json.dumps(rec))
            if st["train_sec"] - st["last_val_sec"] >= a.val_min * 60:
                save(best=do_val())
                last_ck = time.time()
            elif time.time() - last_ck >= a.ckpt_min * 60:
                save()
                last_ck = time.time()
            if a.session_steps and session_steps >= a.session_steps:
                save()
                log(f"SESSION_STOP step={st['step']} train_sec={st['train_sec']:.2f}")
                return
        else:
            st["epoch"] += 1
            st["offset"] = 0
    # --- end of budget: final val subset, save, full-val score for final + best EMA
    log(f"TRAIN_DONE step={st['step']}/{total} train_sec={st['train_sec']:.1f}")
    save(best=do_val())
    n_final = a.final_val_cases or len(ds_val)
    full_idx = np.arange(n_final)
    res = dict(
        run=a.run,
        step=st["step"],
        total_steps=total,
        train_sec=st["train_sec"],
        epochs=st["step"] / len(ds_tr),
        params=n_params,
        best_subset=st["best"],
        protocol="AeroJEPA SuperWing rel-L2 (per_case_field_metrics), val split only",
    )
    ema.apply_to(model)
    res["final_ema_val"] = evaluate(model, spec, ds_val, full_idx, device, a.precision, stats)
    ema.restore(model)
    bk = torch.load(os.path.join(rdir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(bk["model"])
    ema.shadow = bk["ema"]
    ema.apply_to(model)
    res["best_ema_val"] = evaluate(model, spec, ds_val, full_idx, device, a.precision, stats)
    res["best_ema_step"] = bk["step"]
    write_json(res, os.path.join(rdir, "final_val.json"))
    log("FINAL", json.dumps(res))


if __name__ == "__main__":
    main()
