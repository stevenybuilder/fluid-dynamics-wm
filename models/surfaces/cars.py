"""Matched-GPU-time DrivAerML SURFACE matrix: AeroJEPA (stock, pool_learned) vs PhysicsNeMo's
Transolver / GeoTransolver / AB-UPT (/ DoMINO) from the unified external-aero recipe.
One run = one GPU, resumable (re-run the same command).

    python cars.py --run latsurf_final --out runs

Recipe code used as is (imported, never rewritten): datasets.build_dataloaders (reader, transforms,
manifest samplers, collate), loss.LossCalculator, metrics.MetricCalculator, utils.build_muon_optimizer,
utils.resolve_scheduler, output_normalize.normalize_output_to_tensordict, train.forward_pass (one
training step of every baseline). The recipe's own epoch loop (src/train.py main) is NOT used: it stops
only at training.num_epochs and checkpoints / resumes at epoch ends (save_interval 25), so it cannot stop
on a GPU-time budget or resume mid-epoch. The loop below replaces only that.

Recipe README, "Recipe Gallery" (the DrivAerML surface command lines followed here):
  transolver:    "python src/train.py model=transolver_surface dataset=drivaer_ml_surface
                  training.optimizer.lr=1e-3 scheduler@training.scheduler=step_lr training.scheduler.gamma=0.5"
  geotransolver: "python src/train.py model=geotransolver_surface dataset=drivaer_ml_surface compile=false"
  ab_upt:        "python src/train.py model=ab_upt_surface dataset=drivaer_ml_surface_point_sets"
  domino:        "# DoMINO (DRAFT, doesn't run end-to-end)" ... model=domino_surface compile=false lr=1e-3 step_lr 0.5
  compile=false for every run: torch.compile/inductor needs a host C compiler, which this box lacks.
AeroJEPA (arXiv 2605.05586), as superwing/matrix/train_matrix.py PAPER_SIZE / AJ:
  App. C.6: "latent-matching and reconstruction weights λℓ = 1.0 and λr = 1.0, and SIGReg weight
    λs = 0.001"; "AdamW with gradient clipping".  Table 3: Nc = Nt = Nq = 8,192; M = 512; d = 128;
    depth 6; LR 1e-3; "Cosine Warmup"; weight decay 1e-3; grad clip 10.0.  Recipe: betas (0.9, 0.95),
    EMA 0.999, relative_l2_mse recon, latent/SIGReg warmup 5 of 200 epochs, LR warmup 2 of 200 epochs.
Metric: recipe metrics.MetricCalculator "l2" = per case sqrt(sum w*(pred-true)^2 / sum w*true^2) on the
  recipe's training-space targets (Cp, and wss = Cf/0.00313: a pure scale, so rel-L2 equals that of
  Cf = tau/q_inf), wss per component (wss_x/y/z_l2) and as one joint 3-vector (wss_l2), then the mean over
  cases. Reported twice: area-weighted (recipe default measure_weighted=true, w = cell area) and
  unweighted (measure_weighted=false, the published split-A protocol). Same val cells for every model.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
import warnings

import numpy as np
import torch
import torch.nn as nn

# torch 2.13 routes some eager bmm (PhysicsAttention slice aggregation) to Triton kernels whose
# launcher needs a host C compiler, which this box lacks: use the cuBLAS path for ALL runs (matched).
try:
    from torch._native import registry as _nr

    _nr.deregister_op_overrides(disable_dsl_names="triton")
except Exception as _e:  # noqa: BLE001
    print("WARN could not deregister triton overrides:", _e)

warnings.filterwarnings("ignore")
PN = os.environ.get("AERO_ROOT", "/content/superwing/physicsnemo/examples/cfd/external_aerodynamics")
RECIPE = f"{PN}/unified_external_aero_recipe"
RSRC = f"{RECIPE}/src"
AJR = f"{PN}/aerojepa"
DATA = os.environ.get("DRIVAER_DATA", "/content/drivaer/data")
HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, RSRC)  # recipe modules are flat (datasets, loss, metrics, utils, ...)
from hydra import compose, initialize_config_dir  # noqa: E402
import hydra  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402
from datasets import build_dataloaders  # noqa: E402
from loss import LossCalculator  # noqa: E402
from metrics import MetricCalculator, resolve_metrics  # noqa: E402
from output_normalize import (
    normalize_output_to_tensordict,
    require_output_type,  # noqa: E402
    resolve_output_layout,
)
from utils import (
    build_muon_optimizer,
    get_autocast_context,
    recursive_to_device,  # noqa: E402
    resolve_field_weights,
    resolve_scheduler,
)
from physicsnemo.distributed import DistributedManager  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RT = _load("recipe_train", f"{RSRC}/train.py")  # recipe forward_pass
sys.path.insert(0, AJR)  # 'src' = the AeroJEPA recipe package
AJT = _load("aj_train", f"{AJR}/train.py")  # AeroJEPA _forward_sample, _compute_total_loss, ...
from inference import _predict_one_case  # noqa: E402  (AeroJEPA recipe inference path)
from src.losses import build_recon_loss_from_config, build_sigreg_from_config  # noqa: E402
from src.training import ExponentialMovingAverage, build_lr_scheduler  # noqa: E402
from src.training.builders import linear_warmup_weight  # noqa: E402,F401

# ----------------------------------------------------------------- runs
GALLERY_STEP_LR = [
    "training.optimizer.lr=1e-3",
    "scheduler@training.scheduler=step_lr",
    "training.scheduler.gamma=0.5",
]
RUNS = {
    "transolver": dict(
        kind="recipe", model="transolver_surface", dataset="drivaer_ml_surface", over=GALLERY_STEP_LR
    ),
    "geotransolver": dict(
        kind="recipe", model="geotransolver_surface", dataset="drivaer_ml_surface", over=[]
    ),
    "ab_upt": dict(kind="ab_upt", model="ab_upt_surface", dataset="drivaer_ml_surface_point_sets", over=[]),
    "domino": dict(kind="recipe", model="domino_surface", dataset="drivaer_ml_surface", over=GALLERY_STEP_LR),
    "aerojepa": dict(kind="aerojepa", pool=False),
    "aerojepa_pool": dict(kind="aerojepa", pool=True),
    "latsurf": dict(kind="latsurf", pool=False, geo=0, attn=0),
    "latsurf_geo": dict(kind="latsurf", pool=False, geo=1, attn=0),
    "latsurf_geo_attn": dict(kind="latsurf", pool=False, geo=1, attn=1),
    "latsurf_final": dict(kind="latsurf", pool=False, geo=1, attn=1, ls=dict(lat_gate=4, cond_q=1, blocks=6)),
    "latsurf_final_nolat": dict(
        kind="latsurf", pool=False, geo=1, attn=1, ls=dict(lat_gate=0, use_latent=0, cond_q=1, blocks=6)
    ),  # ablation: latent off, all else as latsurf_final
    "latsurf_final_nogeo": dict(
        kind="latsurf", pool=False, geo=0, attn=1, ls=dict(lat_gate=4, cond_q=1, blocks=6)
    ),  # ablation: no nearby input points at the query
    "latsurf_final_noattn": dict(
        kind="latsurf", pool=False, geo=1, attn=0, ls=dict(lat_gate=4, cond_q=1, blocks=6)
    ),  # ablation: no anchor attention (lat_gate and blocks then have no effect)
    "latsurf_final_nolat_nogeo": dict(
        kind="latsurf", pool=False, geo=0, attn=1, ls=dict(lat_gate=0, use_latent=0, cond_q=1, blocks=6)
    ),  # ablation: both reads off, anchor attention on position, normal and condition only
}
AJK = ("aerojepa", "latsurf")  # kinds that use the AeroJEPA data contract, optimizer, EMA and loss
# AeroJEPA data contract on the recipe's drivaer_ml_surface sample (same reader, transforms, cells).
AJ_FWD = {
    "points": "interior.points",
    "normals": "boundaries.vehicle.cell_data.normals",
    "U_inf": "global_data.U_inf",
}
# Surface-contract fields AB-UPT validation needs to put the shared val cells into its own frame.
AB_VAL_FWD = {"points": "interior.points", "center": "global_data.center", "L_ref": "global_data.L_ref"}
AJ_PAPER = [
    "model.trunk.context_encoder.num_layers=6",
    "model.trunk.target_encoder.num_layers=6",
    "model.trunk.decoder.num_layers=6",
    "model.predictor.depth=6",
]  # Table 3 depth 6 (M=512, d=128 = yaml)
AJ_DRIVAER = [  # input/output widths for DrivAerML (all other values: recipe/paper)
    "model.trunk.context_encoder.point_input_dim=6",  # xyz + cell normals
    "model.trunk.context_encoder.use_solid_normals=true",  # ContextTransformer's own normals option
    "model.trunk.target_encoder.point_input_dim=7",  # xyz + Cp + wss(3)
    "model.trunk.decoder.out_dim=4",
    "model.trunk.decoder.cond_dim=3",
    "model.predictor.cond_dim=3",
]
VIRT_EPOCHS = 200.0  # AeroJEPA recipe warmups are in epochs of a 200-epoch run -> fractions of total_steps


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env_int(k, d):
    return int(os.environ.get(k, d))


# ----------------------------------------------------------------- config
def manifest_splits():
    """Train/val split names in DATA/manifest.json. Test splits are never opened."""
    tr = os.environ.get("TRAIN_SPLIT")
    va = os.environ.get("VAL_SPLIT")
    if not (tr and va):
        keys = set(json.load(open(f"{DATA}/manifest.json")).keys())
        tr = tr or ("train" if "train" in keys else "full_train")
        va = va or ("val" if "val" in keys else "full_val")
    for s in (tr, va):
        if "test" in s:
            raise SystemExit(f"refusing split {s!r}: the test split stays closed (--open-test disabled)")
    return tr, va


def recipe_cfg(model, dataset, over, extra=(), splits=True):
    """Recipe Hydra config (conf/train.yaml) with the README command-line overrides."""
    ov = [
        f"model={model}",
        f"dataset={dataset}",
        "compile=false",
        "run_id=drivaer_matrix",
        f"++dataset_overrides.dataset_paths.drivaer_ml={DATA}",
        # separate un-shared val reader that stays at epoch 0 -> the same val cells every pass and
        # for every model (the recipe's own option; see datasets._build_manifest_val_dataset)
        "++dataset_overrides.independent_validation=true",
        f"precision={os.environ.get('RECIPE_PRECISION', 'bfloat16')}",
        f"dataloader.num_workers={env_int('NUM_WORKERS', 4)}",
    ]
    if splits:
        tr, va = manifest_splits()
        ov += [f"train_split={tr}", f"val_split={va}"]
    if os.environ.get("DEVICE", "cuda") == "cpu":
        ov += ["dataloader.use_streams=false", "dataloader.pin_memory=false", "dataloader.prefetch_factor=1"]
    if os.environ.get("SAMPLING_RESOLUTION"):
        ov += [f"sampling_resolution={os.environ['SAMPLING_RESOLUTION']}"]
    ov += list(over) + list(extra) + os.environ.get("RECIPE_OVERRIDES", "").split()
    with initialize_config_dir(config_dir=f"{RECIPE}/conf", version_base=None):
        return compose(config_name="train", overrides=ov)


def ab_upt_cpu_overrides():
    """CPU smoke test only: smaller AB-UPT point sets (training uses the yaml's 65536/16384/16384)."""
    n = os.environ.get("AB_UPT_POINTS")
    if not n:
        return []
    n = int(n)
    return [
        f"dataset_reader_overrides.point_sets.geometry.count={4 * n}",
        f"dataset_reader_overrides.point_sets.supernodes.count={n}",
        f"dataset_reader_overrides.point_sets.surface_anchors.count={n}",
        f"sampling_resolution={n}",
    ]


def aj_cfg():
    tok = os.environ.get("AJ_TOKENS")
    ov = ["data.path=/nonexistent"] + AJ_PAPER + AJ_DRIVAER
    if tok:
        ov += [
            f"model.trunk.context_encoder.max_point_tokens={tok}",
            f"model.trunk.target_encoder.max_point_tokens={tok}",
        ]
    with initialize_config_dir(config_dir=f"{AJR}/conf", version_base=None):
        return compose(config_name="config", overrides=ov)


# ----------------------------------------------------------------- pool_learned
class LearnedPool(nn.Module):
    """model.pool_learned (off by default). PhysicsNeMo's mean pooling averages the RAW fields over a token's nodes, so a
    token starts from n_fields averaged numbers however wide it is. Here an MLP sees every node's fields and its offset
    from the centre (in units of the token's own radius) before pooling (mean + max), as src/model.py does in 2-D."""

    # copied verbatim from nvidia/project/pnm/model.py (class LearnedPool)
    def __init__(self, in_dim, d):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(in_dim + 4, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Linear(2 * d, d)

    def forward(self, pos, feat, centres, groups):
        """pos (N,3), feat (T,N,F), centres (M,3), groups (idx, w) -> (T,M,d)."""
        idx, w = groups
        tok, col = (w > 0).nonzero(as_tuple=True)  # each real (token, node) pair once
        node, M, T = idx[tok, col], centres.shape[0], feat.shape[0]
        rel = (pos[node] - centres[tok]).float()
        n = torch.zeros(M, device=pos.device).index_add_(0, tok, torch.ones_like(rel[:, 0]))[:, None]
        rad = torch.zeros(M, device=pos.device).index_add_(0, tok, rel.norm(dim=-1))[:, None] / n + 1e-6
        geo = torch.cat([rel / rad[tok], rad[tok].log()], -1)
        h = self.point(torch.cat([feat[:, node], geo.expand(T, -1, -1).to(feat)], -1)).float()  # (T,E,d)
        mean = torch.zeros(T, M, h.shape[-1], device=h.device).index_add_(1, tok, h) / n
        mx = torch.full_like(mean, float("-inf")).scatter_reduce_(
            1, tok[None, :, None].expand_as(h), h, "amax"
        )
        return self.out(torch.cat([mean, mx], -1))


def _tokenize_single_learned(self, *, point_positions, point_features):
    """Replaces PointTransformer._tokenize_single: the stock tokenizer still picks the centres (FPS) and each
    centre's kNN cluster (positions only); LearnedPool replaces the mean of the raw features over the cluster."""
    coords, _, idx = self.tokenizer.tokenize_with_clusters(
        point_positions=point_positions, point_features=point_positions[:, :1]
    )
    if point_features.shape[-1] != self._pool_in_dim:  # AeroJEPA.build_target_token_coords: coords only
        return coords, point_positions.new_zeros(coords.shape[0], self.feature_in.in_features)
    if idx is None:  # fewer points than tokens: identity tokens, each its own one-node group
        idx = torch.arange(coords.shape[0], device=coords.device)[:, None]
    w = torch.full(idx.shape, 1.0 / idx.shape[1], device=coords.device)
    return coords, self.learned_pool(point_positions, point_features[None], coords, (idx, w))[0]


def _tokenize_batched_refused(self, **_):
    raise NotImplementedError("pool_learned is wired for the single-sample path the matrix uses")


def install_pool_learned(model):
    """Both tokenizers: target (flow) encoder AND context (geometry) encoder, since at inference AeroJEPA
    predicts flow tokens from geometry tokens. As pnm/model.py: feature_in becomes Linear(d, d)."""
    for enc in (model.trunk.context_encoder.encoder, model.trunk.target_encoder.encoder):
        in_dim, d = enc.feature_in.in_features, enc.feature_in.out_features
        enc.learned_pool = LearnedPool(in_dim, d)
        enc.feature_in = nn.Linear(d, d)
        enc._pool_in_dim = in_dim
        enc._tokenize_single = types.MethodType(_tokenize_single_learned, enc)
        enc._tokenize_batched = types.MethodType(_tokenize_batched_refused, enc)
    return model


# ----------------------------------------------------------------- AeroJEPA adapter
def pick(n, k, gen):
    if k <= 0 or k >= n:
        return torch.arange(n)
    return torch.randperm(n, generator=gen)[:k]


def aj_sample(fk, targets, measure, pos_scale, gen, nc, nt, nq, device):
    """Recipe drivaer_ml_surface sample (collated, tensor mode) -> AeroJEPA single-sample dict.
    Context = Nc cells (xyz, normals), target encoder = Nt cells (xyz, Cp, wss), queries = Nq cells
    (targets Cp, wss), three independent draws from the SAME cells the recipe sampled this step
    (as SuperWingDataset draws s_idx, t_idx, q_idx); nq <= 0 -> all cells."""
    pos = fk["points"][0].float() * pos_scale  # isotropic: recipe coords -> about [-1, 1]
    nrm = fk["normals"][0].float()
    u = fk["U_inf"].reshape(-1)[:3].float()
    y = torch.cat([targets["pressure"][0].reshape(-1, 1), targets["wss"][0].reshape(-1, 3)], -1).float()
    n = pos.shape[0]
    ci, ti, qi = (pick(n, k, gen).to(pos.device) for k in (nc, nt, nq))
    s = dict(
        gen_params=u / u.norm().clamp_min(1e-12),  # one operating condition in DrivAerML: unit U_inf
        context_pos=pos[ci],
        context_feat=torch.cat([pos[ci], nrm[ci]], -1),  # [xyz, normals] (point.py layout)
        target_surface_pos=pos[ti],
        target_surface_main_feat=torch.cat([pos[ti], y[ti]], -1),
        target_volume_pos=pos.new_zeros(0, 3),
        target_volume_feat=pos.new_zeros(0, 7),
        query_pos=pos[qi],
        query_target=y[qi],
        query_sdf=pos.new_zeros(len(qi), 1),
        ls_cnrm=nrm[ci],
        ls_qnrm=nrm[qi],
    )
    w = None
    if measure is not None:
        m = measure.reshape(-1)[qi].float()
        w = m / m.mean().clamp_min(1e-30)
    return {k: v.to(device) for k, v in s.items()}, (None if w is None else w.to(device))


# ----------------------------------------------------------------- build
class Ctx:
    pass


def build(run, device, with_data=True):
    """Everything a run needs: model, data loaders, loss/metric calculators."""
    spec = RUNS[run]
    c = Ctx()
    c.run, c.spec, c.kind, c.device = run, spec, spec["kind"], device
    if c.kind in AJK:
        c.cfg = recipe_cfg("transolver_surface", "drivaer_ml_surface", [], splits=with_data)
        with open_dict(c.cfg):
            c.cfg.forward_kwargs = AJ_FWD  # same reader + transforms + cells, AeroJEPA's contract
        c.ajcfg = aj_cfg()
        if c.kind == "latsurf":
            from latsurf import LatSurf

            if (
                os.environ.get("LS_KNN", "warp") != "torch"
            ):  # exact k-nearest search on the GPU (gpu/knn_ops.py); needed at 131,072 input points
                sys.path.insert(0, os.path.join(HERE, "../../gpu"))
                from knn_ops import knn as _knn

                LatSurf.knn_fn = staticmethod(lambda p, q, k: _knn(p, q, k, os.environ.get("LS_KNN", "warp")))
            model = LatSurf(
                geo=spec["geo"],
                attn=spec["attn"],
                stride=env_int("LS_STRIDE", 4),
                d=env_int("LS_D", 16),
                anchors=env_int("LS_ANCHORS", 1024),
                k=env_int("LS_K", 16),
                **spec.get("ls", {}),
            )
        else:
            model = hydra.utils.instantiate(c.ajcfg.model)
            if spec["pool"]:
                install_pool_learned(model)
        lc = copy.deepcopy(c.ajcfg.training.loss)
        lc.recon.weight, lc.latent.weight, lc.sigreg.weight = 1.0, 1.0, 1e-3  # App. C.6
        c.loss_cfg = lc
        c.fns = (
            build_recon_loss_from_config(lc.recon),
            build_sigreg_from_config(lc.sigreg),
            build_sigreg_from_config(lc.sigreg_context),
        )
        c.nc, c.nt, c.nq = (env_int(k, 8192) for k in ("AJ_NC", "AJ_NT", "AJ_NQ"))
        c.area_w = env_int("AJ_AREA_W", 1) == 1
        c.chunk = env_int("AJ_CHUNK", 65536)
    else:
        extra = ab_upt_cpu_overrides() if c.kind == "ab_upt" else []
        c.cfg = recipe_cfg(spec["model"], spec["dataset"], spec["over"], extra, splits=with_data)
        model = None
    c.target_config = {"pressure": "scalar", "wss": "vector"}
    if with_data:
        c.train_loader, c.val_loader, _, info = build_dataloaders(c.cfg)
        c.target_config = info["targets"]
        if c.kind == "ab_upt":  # shared val cells (surface pipeline) + AB-UPT's own geometry inputs
            c.vcfg = recipe_cfg("transolver_surface", "drivaer_ml_surface", [])
            with open_dict(c.vcfg):
                c.vcfg.forward_kwargs = AB_VAL_FWD
            _, c.shared_val_loader, _, _ = build_dataloaders(c.vcfg)
    else:
        with open_dict(c.cfg):
            c.cfg.out_dim = 4  # pressure (1) + wss (3); build_dataloaders derives the same from targets
    if model is None:
        model = hydra.utils.instantiate(c.cfg.model, _convert_="partial")
    c.model = model.to(device)
    c.n_params = sum(p.numel() for p in c.model.parameters())
    c.output_type = require_output_type(c.cfg) if c.kind not in AJK else "tensors"
    c.layout = resolve_output_layout(c.cfg) if c.kind not in AJK else {}
    metrics = resolve_metrics(c.cfg)
    c.metric_w = MetricCalculator(target_config=c.target_config, metrics=metrics, measure_weighted=True)
    c.metric_u = MetricCalculator(target_config=c.target_config, metrics=metrics, measure_weighted=False)
    c.loss_calc = LossCalculator(
        target_config=c.target_config,
        loss_type=c.cfg.training.get("loss_type", "huber"),
        field_weights=resolve_field_weights(c.cfg),
        measure_weighted=bool(c.cfg.get("measure_weighted", True)),
    )
    return c


def recipe_precision():
    return os.environ.get("RECIPE_PRECISION", "bfloat16")


def aj_precision():
    return {"bfloat16": "bf16", "float32": "fp32", "float16": "fp16"}[recipe_precision()]


def val_precision():
    """Precision of every validation pass (predict); default = the training precision, as in all earlier runs."""
    return os.environ.get("VAL_PRECISION") or recipe_precision()


def aj_val_precision():
    return {"bfloat16": "bf16", "float32": "fp32", "float16": "fp16"}[val_precision()]


def build_optim(c, total):
    """Baselines: the recipe's Muon+AdamW and its scheduler config, schedule length = total_steps updates.
    AeroJEPA: its recipe's AdamW + warmup_cosine (warmup 2/200 epochs = 1% of steps, floor 0.05)."""
    if c.kind in AJK:
        o = c.ajcfg.training.optimizer
        opt = torch.optim.AdamW(
            c.model.parameters(), lr=float(o.lr), weight_decay=float(o.weight_decay), betas=tuple(o.betas)
        )
        warm = max(1, int(round(0.01 * total)))
        sched = build_lr_scheduler(
            opt, name="warmup_cosine", epochs=1, steps_per_epoch=total, warmup_steps=warm, min_lr_ratio=0.05
        )
        return (
            opt,
            sched,
            dict(
                optimizer="AdamW lr 1e-3 wd 1e-3 betas (0.9,0.95)",
                schedule=f"linear warmup {warm} steps + half-cosine to 0.05x",
                grad_clip=10.0,
                ema=0.999,
            ),
        )
    cfg = copy.deepcopy(c.cfg)  # calibration and the real run each start from the composed config
    with open_dict(cfg):
        sc = cfg.training.scheduler
        note = ""
        if "StepLR" in sc._target_:
            # Gallery: StepLR every step_size=100 of num_epochs=500 epochs -> same fraction of total_steps
            frac = float(sc.step_size) / float(cfg.training.num_epochs)
            sc.step_size = max(1, int(round(frac * total)))
            cfg.training.scheduler_update_mode = "step"
            note = f"StepLR gamma {sc.gamma} every {sc.step_size} updates ({frac:.2f} of the run)"
        cfg.training.num_epochs = 1
    resolve_scheduler(cfg, updates_per_epoch=total)
    opt = build_muon_optimizer(c.model, cfg, compile_optimizer=False)
    sched = hydra.utils.instantiate(cfg.training.scheduler, optimizer=opt)
    if not note:
        note = (
            f"OneCycleLR max_lr {cfg.training.optimizer.lr} pct_start {cfg.training.scheduler.pct_start} "
            f"div {cfg.training.scheduler.get('div_factor')} final_div {cfg.training.scheduler.get('final_div_factor')}"
            f" over sched.total_steps={getattr(sched, 'total_steps', None)} updates"
        )
    return (
        opt,
        sched,
        dict(
            optimizer=f"recipe Muon(2-D)+AdamW lr {cfg.training.optimizer.lr} "
            f"wd {cfg.training.optimizer.weight_decay}",
            schedule=note,
            grad_clip=None,
            ema=None,
        ),
    )


# ----------------------------------------------------------------- steps
def term_weights(c, step, total):
    ep = VIRT_EPOCHS * step / max(1, total)  # 5/200-epoch warmups -> 2.5% of steps
    return AJT._compute_term_weights(ep, c.loss_cfg, None)


def train_step(c, batch, step, total, opt, sched, ema, seed):
    b = recursive_to_device(batch, c.device)
    if c.kind in AJK:
        gen = torch.Generator().manual_seed(seed * 1000003 + step)
        s, w = aj_sample(
            b["forward_kwargs"],
            b["targets"],
            b.get("target_measure"),
            c.pos_scale,
            gen,
            c.nc,
            c.nt,
            c.nq,
            c.device,
        )
        tw = term_weights(c, step, total)
        from src.training import get_autocast_context as aj_autocast

        if c.kind == "latsurf":
            with aj_autocast(c.device, aj_precision()):
                pf = c.model(s["context_pos"], s["ls_cnrm"], s["gen_params"], s["query_pos"], s["ls_qnrm"])
            loss = c.fns[0](pf.float(), s["query_target"], point_weights=w if c.area_w else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(c.model.parameters(), 10.0)
            opt.step()
            sched.step()
            ema.update(c.model)
            return loss, {"recon": loss.detach(), "gnorm": gn.detach()}
        with aj_autocast(c.device, aj_precision()):
            pf, pfeat, ctx, tgt, _, _ = AJT._forward_sample(c.model, s, run_reconstruction=True)
            rec = c.fns[0](pf, s["query_target"], point_weights=w if c.area_w else None)
            loss, parts = AJT._compute_total_loss(
                pred_field=None,
                query_target=s["query_target"],
                pred_features=pfeat,
                context_tokens=ctx,
                target_tokens=tgt,
                recon_loss_fn=c.fns[0],
                sigreg_loss_fn=c.fns[1],
                sigreg_context_loss_fn=c.fns[2],
                loss_cfg=c.loss_cfg,
                term_weights=tw,
            )
            loss = loss + tw["recon"] * rec
        parts["recon"] = rec.detach()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(c.model.parameters(), 10.0)
        opt.step()
        sched.step()
        ema.update(c.model)
        parts["gnorm"] = gn.detach()
        return loss, parts
    nq = env_int(
        "BL_NQ", 0
    )  # tuned baseline: a random subset of the sampled cells per step (validation always uses all shared cells)
    if nq:
        n = b["targets"]["pressure"].shape[1]
        idx = torch.randperm(
            n, device=c.device, generator=torch.Generator(device=c.device).manual_seed(seed * 1000003 + step)
        )[:nq]
        cut = lambda v: v[:, idx] if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == n else v
        b["forward_kwargs"] = {k: cut(v) for k, v in b["forward_kwargs"].items()}
        tg = b["targets"]
        b["targets"] = (
            type(tg)({k: cut(v) for k, v in tg.items()}, batch_size=[])
            if hasattr(tg, "batch_size")
            else {k: cut(v) for k, v in tg.items()}
        )
        b["target_measure"] = cut(b["target_measure"])
    # baselines: exactly the recipe's train step (train._run_epoch): zero_grad, backward, step, sched.step
    loss, losses, metrics = RT.forward_pass(
        b,
        c.model,
        recipe_precision(),
        c.loss_calc,
        c.metric_w,
        output_type=c.output_type,
        target_config=c.target_config,
        output_layout=c.layout,
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    return loss, {**dict(losses.items()), **dict(metrics.items())}


# ----------------------------------------------------------------- data order
class ListSampler(torch.utils.data.Sampler):
    def __init__(self, idx):
        self.idx = list(idx)

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


def ordered(loader, base_sampler, epoch, start=0, stop=None):
    """Iterate `loader` over base_sampler's epoch order [start:stop]. Reader subsampling is seeded by
    (seed, epoch, sample index) and SubsampleMesh is a no-op after it, so a resumed epoch reproduces
    the same cells for the remaining samples."""
    base_sampler.set_epoch(epoch)
    order = list(iter(base_sampler))
    loader.sampler = ListSampler(order[start:stop])
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    return order[start:stop], loader


def case_names(loader, idx):
    ds = loader.dataset
    r = ds.reader
    out = []
    for i in idx:
        p = r._paths[i]
        try:
            out.append(p.relative_to(r._root).parts[0])
        except Exception:  # noqa: BLE001
            out.append(str(p))
    return out


# ----------------------------------------------------------------- eval
def predict(c, batch, shared=None, case_pos=0):
    """-> (pred TensorDict, targets, measure) on the shared val cells."""
    b = recursive_to_device(batch, c.device)
    fk = b["forward_kwargs"]
    if c.kind in AJK:
        gen = torch.Generator().manual_seed(1000 + case_pos)  # fixed context / target draws per val case
        s, _ = aj_sample(fk, b["targets"], None, c.pos_scale, gen, c.nc, c.nt, 0, c.device)
        if c.kind == "latsurf":
            from src.training import get_autocast_context as aj_autocast

            with aj_autocast(c.device, aj_val_precision()):
                pred = c.model(
                    s["context_pos"],
                    s["ls_cnrm"],
                    s["gen_params"],
                    s["query_pos"],
                    s["ls_qnrm"],
                    chunk=min(c.chunk, 16384),
                )[None].float()
        else:
            pred = _predict_one_case(
                model=c.model, sample=s, device=c.device, precision=aj_val_precision(), chunk_size=c.chunk
            )[None].to(c.device)
        tg, ms = b["targets"], b.get("target_measure")
    elif c.kind == "ab_upt":
        sb = recursive_to_device(shared, c.device)
        sf = sb["forward_kwargs"]
        # surface pipeline: x_s = (x - center) / L_ref (CenterMesh before NonDim); AB-UPT point sets: x / L_ref
        q = sf["points"] + sf["center"].reshape(1, 1, 3) / sf["L_ref"].reshape(1, 1, 1)
        with get_autocast_context(val_precision()):
            out = c.model(
                geometry=fk["geometry"],
                supernodes=fk["supernodes"],
                surface_anchors=fk["surface_anchors"],
                surface_queries=q,
                parameters=fk["parameters"],
            )
        pred = out
        tg, ms = sb["targets"], sb.get("target_measure")
        c.last_shift_check = float((fk["geometry"][0].mean(0) - q[0].mean(0)).norm())
    else:
        with get_autocast_context(val_precision()):
            pred = c.model(**fk)
        tg, ms = b["targets"], b.get("target_measure")
    ptd = normalize_output_to_tensordict(pred, c.target_config, c.output_type, targets=tg, **(c.layout or {}))
    return ptd.float(), tg.float(), (None if ms is None else ms.float())


@torch.no_grad()
def evaluate(c, n_cases=None):
    """Mean over val cases of the recipe metric, area-weighted ('aw/') and unweighted ('uw/')."""
    c.model.eval()
    vs = c.val_loader.sampler if not hasattr(c, "_val_base") else c._val_base
    c._val_base = vs
    order, loader = ordered(c.val_loader, vs, 0, 0, n_cases)
    names = case_names(c.val_loader, order)
    shared_it = None
    if c.kind == "ab_upt":
        svs = getattr(c, "_sval_base", c.shared_val_loader.sampler)
        c._sval_base = svs
        sorder, sloader = ordered(c.shared_val_loader, svs, 0, 0, n_cases)
        assert case_names(c.shared_val_loader, sorder) == names, "AB-UPT / shared val case order differs"
        shared_it = iter(sloader)
    acc, per_case = {}, []
    for k, batch in enumerate(loader):
        shared = next(shared_it) if shared_it is not None else None
        ptd, tg, ms = predict(c, batch, shared, k)
        row = {}
        for pre, mc in (("aw/", c.metric_w), ("uw/", c.metric_u)):
            for key, v in mc(ptd, tg, ms).items():
                row[pre + key] = float(v)
        row["case"] = names[k]
        per_case.append(row)
        for key, v in row.items():
            if key != "case":
                acc[key] = acc.get(key, 0.0) + v
    c.model.train()
    n = max(1, len(per_case))
    out = {k: v / n for k, v in acc.items()}
    out["score"] = 0.5 * (out["aw/pressure_l2"] + out["aw/wss_l2"])  # selection: area-weighted p + joint wss
    out["n_cases"] = len(per_case)
    if c.kind == "ab_upt":
        out["ab_upt_frame_check"] = round(getattr(c, "last_shift_check", float("nan")), 4)
    return out, per_case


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
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def write_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def pos_scale_from(c, n=4):
    """AeroJEPA's Fourier PE assumes coords in [-1, 1] (SuperWing normalize_xyz). One isotropic factor
    from the first n training cases (fixed at first launch, stored in the checkpoint)."""
    _, loader = ordered(c.train_loader, c._train_base, 0, 0, n)
    m = 0.0
    for b in loader:
        m = max(m, float(b["forward_kwargs"]["points"].abs().max()))
    return 1.0 / (1.05 * m)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=sorted(RUNS))
    ap.add_argument("--out", default=f"{HERE}/runs")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    ap.add_argument("--budget-h", type=float, default=float(os.environ.get("BUDGET_H", 2.5)))
    ap.add_argument("--steps", type=int, default=env_int("STEPS", 0) or None)
    ap.add_argument("--calib", default=os.environ.get("CALIB", "10,60"), help="calibration window (steps)")
    ap.add_argument("--ckpt-min", type=float, default=float(os.environ.get("CKPT_MIN", 10)))
    ap.add_argument("--val-min", type=float, default=float(os.environ.get("VAL_MIN", 20)))
    ap.add_argument("--val-cases", type=int, default=env_int("VAL_CASES", 8))
    ap.add_argument("--final-val-cases", type=int, default=env_int("FINAL_VAL_CASES", 0), help="0 = all")
    ap.add_argument(
        "--session-steps",
        type=int,
        default=env_int("SESSION_STEPS", 0),
        help="test only: stop this session after N steps (no final eval)",
    )
    ap.add_argument("--seed", type=int, default=env_int("SEED", 42))
    ap.add_argument("--params", action="store_true", help="param count only (no data, CPU ok)")
    ap.add_argument(
        "--val-digest", action="store_true", help="hash of the val cells/targets this run is scored on"
    )
    ap.add_argument("--open-test", action="store_true", help="never used in this matrix")
    a = ap.parse_args()
    if a.open_test:
        raise SystemExit("--open-test is disabled for the matrix (validation only)")
    os.environ["DEVICE"] = a.device
    if a.device == "cpu":
        torch.set_num_threads(env_int("TORCH_THREADS", 4))
    DistributedManager.initialize()
    device = torch.device(a.device if a.device == "cpu" else "cuda:0")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    if a.params:
        c = build(a.run, device, with_data=False)
        res = dict(run=a.run, params=c.n_params, params_M=round(c.n_params / 1e6, 3))
        print(json.dumps(res))
        return
    if a.val_digest:  # all runs must print the same digest: identical val cells, targets and measures
        import hashlib

        c = build(a.run, device)
        vl = c.shared_val_loader if c.kind == "ab_upt" else c.val_loader
        order, loader = ordered(vl, vl.sampler, 0, 0, 2)
        h = hashlib.sha1()
        for b in loader:
            fk = b["forward_kwargs"]  # cell centroids under each model's own input name
            pts = fk["points"] if "points" in fk else fk.get("embedding", fk.get("local_embedding"))[..., :3]
            pts = pts.float().contiguous()
            for t in (pts, b["targets"]["pressure"], b["targets"]["wss"], b["target_measure"]):
                h.update(t.float().contiguous().cpu().numpy().tobytes())
        print(
            json.dumps(
                dict(
                    run=a.run,
                    val_cases=case_names(vl, order),
                    n_cells=int(b["targets"]["pressure"].numel()),
                    digest=h.hexdigest()[:16],
                )
            )
        )
        return
    rdir = os.path.join(a.out, a.run)
    os.makedirs(rdir, exist_ok=True)
    c = build(a.run, device)
    c._train_base = c.train_loader.sampler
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
        pos_scale=None,
    )
    resumed = os.path.exists(ck_last)
    ck = None
    if resumed:
        ck = torch.load(ck_last, map_location=device, weights_only=False)
        st = ck["state"]
        log(
            f"RESUME step={st['step']} total={st['total_steps']} train_sec={st['train_sec']:.3f} "
            f"epoch={st['epoch']} offset={st['offset']}"
        )
    if c.kind in AJK:
        if st["pos_scale"] is None:
            st["pos_scale"] = pos_scale_from(c)
        c.pos_scale = st["pos_scale"]
    n_train = len(c._train_base)

    # --- calibration on first launch: median step time on a throwaway copy, then re-init from the seed
    if st["total_steps"] is None:
        if a.steps:
            st["total_steps"] = int(a.steps)
            st["calib"] = dict(mode="STEPS override", steps=int(a.steps))
        else:
            c0, c1 = (int(x) for x in a.calib.split(","))
            opt, sched, _ = build_optim(c, 10**6)
            ema = ExponentialMovingAverage(c.model, decay=0.999) if c.kind in AJK else None
            times = []
            _, loader = ordered(c.train_loader, c._train_base, 10**6, 0, c1)
            for k, b in enumerate(loader):
                t0 = time.perf_counter()
                try:
                    train_step(c, b, k, 10**6, opt, sched, ema, a.seed)
                except torch.cuda.OutOfMemoryError:
                    raise SystemExit(
                        "OOM during calibration: for the recipe models try "
                        "RECIPE_OVERRIDES='model.activation_checkpointing=true'"
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if k >= c0:
                    times.append(time.perf_counter() - t0)
            ms = 1e3 * float(np.median(times))
            total = int(a.budget_h * 3600 / (ms / 1e3))
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
            del opt, sched, ema
            torch.manual_seed(a.seed)
            random.seed(a.seed)
            np.random.seed(a.seed)
            c2 = build(a.run, device, with_data=False)  # identical init (same seed), fresh optimizer below
            c.model = c2.model
            st["total_steps"] = total
            st["calib"] = dict(
                mode="measured",
                window=[c0, c1],
                median_ms=ms,
                mean_ms=1e3 * float(np.mean(times)),
                budget_h=a.budget_h,
                peak_GiB=peak,
            )
            log(f"CALIB median {ms:.1f} ms/step -> total_steps={total} (peak {peak} GiB)")
    total = st["total_steps"]
    opt, sched, optinfo = build_optim(c, total)
    ema = ExponentialMovingAverage(c.model, decay=0.999) if c.kind in AJK else None
    if resumed:
        c.model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        set_rng(ck["rng"])
    budget = a.budget_h * 3600.0
    conf = dict(
        run=a.run,
        kind=c.kind,
        params=c.n_params,
        total_steps=total,
        n_train_cases=n_train,
        epochs_at_total=round(total / max(1, n_train), 2),
        budget_h=a.budget_h,
        calib=st["calib"],
        **optinfo,
        precision=recipe_precision(),
        batch_size=1,
        seed=a.seed,
        baseline_cells_per_step=env_int("BL_NQ", 0),
        sampling_resolution=int(c.cfg.sampling_resolution),
        splits=manifest_splits(),
        forward_kwargs=OmegaConf.to_container(c.cfg.get("forward_kwargs"), resolve=False),
        val=dict(
            subset_cases=a.val_cases,
            every_train_min=a.val_min,
            precision=val_precision(),
            metric="recipe MetricCalculator l2 per case, mean over cases; aw/ = measure_weighted "
            "(cell area), uw/ = unweighted; wss_l2 = joint 3-vector",
        ),
        device=str(device),
        torch=torch.__version__,
    )
    if c.kind in AJK:
        conf.update(
            aj=dict(
                pool_learned=c.spec["pool"],
                Nc=c.nc,
                Nt=c.nt,
                Nq=c.nq,
                area_weighted_recon=c.area_w,
                pos_scale=c.pos_scale,
                tokens=int(c.ajcfg.model.trunk.context_encoder.max_point_tokens),
                d=int(c.ajcfg.model.trunk.context_encoder.token_dim),
                loss=OmegaConf.to_container(c.loss_cfg),
            )
        )
    write_json(conf, os.path.join(rdir, "config.json"))
    log_f = open(os.path.join(rdir, "train.jsonl"), "a")
    last_ck = time.time()
    session = 0

    def save(best=False):
        obj = dict(
            model=c.model.state_dict(),
            ema=None if ema is None else ema.shadow,
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            rng=rng_state(),
            run=a.run,
            state=st,
            step=st["step"],
            total_steps=total,
        )
        atomic_save(obj, ck_last)
        if best:
            atomic_save(obj, os.path.join(rdir, "best.pt"))

    def do_val(n_cases):
        if ema is not None:
            ema.apply_to(c.model)
        v, rows = evaluate(c, n_cases)
        if ema is not None:
            ema.restore(c.model)
        v.update(step=st["step"], train_sec=round(st["train_sec"], 1))
        return v, rows

    def val_and_save():
        v, rows = do_val(a.val_cases)
        st["val_hist"].append(v)
        with open(
            os.path.join(rdir, "val.jsonl"), "a"
        ) as f:  # one line per check: mean, every car's row, precision
            f.write(json.dumps(dict(v, precision=val_precision(), per_case=rows)) + "\n")
        if env_int(
            "KEEP_VAL_CKPT", 0
        ):  # weights of every check, never overwritten (heldout_cars.py can load them)
            os.makedirs(os.path.join(rdir, "val_ckpt"), exist_ok=True)
            atomic_save(
                dict(
                    model=c.model.state_dict(),
                    ema=None if ema is None else ema.shadow,
                    run=a.run,
                    step=st["step"],
                    state=dict(pos_scale=st["pos_scale"], step=st["step"], train_sec=st["train_sec"]),
                ),
                os.path.join(rdir, "val_ckpt", f"step_{st['step']:06d}.pt"),
            )
        isbest = st["best"] is None or v["score"] < st["best"]["score"]
        if isbest:
            st["best"] = v
        st["last_val_sec"] = st["train_sec"]
        log(
            "VAL",
            json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()}),
            "best" if isbest else "",
        )
        save(best=isbest)

    stop = False
    while not stop:
        _, loader = ordered(c.train_loader, c._train_base, st["epoch"], st["offset"])
        for b in loader:
            if st["step"] >= total or st["train_sec"] >= budget:
                stop = True
                break
            t0 = time.perf_counter()
            loss, parts = train_step(c, b, st["step"], total, opt, sched, ema, a.seed)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            st["train_sec"] += dt
            st["step"] += 1
            st["offset"] += 1
            session += 1
            if st["step"] % 50 == 0 or session <= 3 or st["step"] <= 10:
                rec = {k: float(v) for k, v in parts.items() if torch.is_tensor(v) and v.numel() == 1}
                rec.update(
                    step=st["step"],
                    loss=float(loss),
                    lr=sched.get_last_lr()[0],
                    ms=1e3 * dt,
                    train_sec=round(st["train_sec"], 2),
                    epoch=st["epoch"],
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if st["step"] % 500 == 0 or session <= 3:
                    log(
                        "step",
                        json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in rec.items()}),
                    )
            if st["train_sec"] - st["last_val_sec"] >= a.val_min * 60:
                val_and_save()
                last_ck = time.time()
            elif time.time() - last_ck >= a.ckpt_min * 60:
                save()
                last_ck = time.time()
            if a.session_steps and session >= a.session_steps:
                save()
                log(f"SESSION_STOP step={st['step']} train_sec={st['train_sec']:.2f}")
                return
        else:
            st["epoch"] += 1
            st["offset"] = 0
    # --- end of budget: val subset, save, then full validation of final and best weights
    log(f"TRAIN_DONE step={st['step']}/{total} train_sec={st['train_sec']:.1f}")
    val_and_save()
    n_final = a.final_val_cases or None
    res = dict(
        run=a.run,
        step=st["step"],
        total_steps=total,
        train_sec=st["train_sec"],
        epochs=st["step"] / max(1, n_train),
        params=c.n_params,
        best_subset=st["best"],
        protocol="recipe MetricCalculator l2, val split only, shared val cells",
    )
    res["final_val"], rows_final = do_val(n_final)
    bk = torch.load(os.path.join(rdir, "best.pt"), map_location=device, weights_only=False)
    c.model.load_state_dict(bk["model"])
    if ema is not None:
        ema.shadow = bk["ema"]
    res["best_val"], rows_best = do_val(n_final)
    res["best_step"] = bk["step"]
    res["per_case_final"], res["per_case_best"] = rows_final, rows_best
    write_json(res, os.path.join(rdir, "final_val.json"))
    log("FINAL", json.dumps({k: res[k] for k in ("final_val", "best_val", "best_step", "step")}))


if __name__ == "__main__":
    main()
