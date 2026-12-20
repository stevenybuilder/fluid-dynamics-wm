"""Latent-grid room training, validation and point queries.

See README.md for data preparation and the one-hour recipe.
"""

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from physicsnemo import Module
from physicsnemo.core import ModelMetaData

import dc_common as D  # noqa: E402

NX, NY, NZ, N = D.NX, D.NY, D.NZ, D.NPTS
DEV = torch.device("cuda:0")
RANK, WORLD = (
    0,
    1,
)  # set from physicsnemo DistributedManager when launched by torchrun (DDP); 0, 1 = single GPU


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- inputs (same information as the recipe UNet)
def pos_embed_zyx():
    """recipe train.py main() embedding, verbatim, returned as (9, NZ, NY, NX)."""
    x = np.linspace(-1, 1, NX)
    y = np.linspace(-1, 1, NY)
    z = np.linspace(-1, 1, NZ)
    xv, yv, zv = np.meshgrid(x, y, z, indexing="ij")
    pe = np.stack(
        (
            xv,
            np.sin(xv * 72 * np.pi / 2),
            np.cos(xv * 72 * np.pi / 2),
            yv,
            np.sin(yv * 8 * np.pi / 2),
            np.cos(yv * 8 * np.pi / 2),
            zv,
            np.sin(zv * 8 * np.pi / 2),
            np.cos(zv * 8 * np.pi / 2),
        ),
        axis=0,
    )
    return np.ascontiguousarray(pe.transpose(0, 3, 2, 1)).astype(np.float32)


def ijk(idx):
    return idx % NX, (idx // NX) % NY, idx // (NX * NY)


def pe_points(idx):
    """the same 9 channels at flat indices idx (any shape) -> (..., 9) float32."""
    ix, iy, iz = ijk(idx)
    x = ix.float() * (2.0 / (NX - 1)) - 1
    y = iy.float() * (2.0 / (NY - 1)) - 1
    z = iz.float() * (2.0 / (NZ - 1)) - 1
    ax, ay, az = x * (36 * math.pi), y * (4 * math.pi), z * (4 * math.pi)
    return torch.stack([x, ax.sin(), ax.cos(), y, ay.sin(), ay.cos(), z, az.sin(), az.cos()], -1)


def xyz_points(idx):
    """isotropic normalized physical coordinates (dc_common.coords) on the GPU -> (..., 3)."""
    ix, iy, iz = ijk(idx)
    lo, d, c = D._LO, D._D, D._CEN
    return torch.stack(
        [(lo[k] + i.float() * d[k] - c[k]) * D.POS_SCALE for k, i in enumerate((ix, iy, iz))], -1
    )


def grid_input(x, pe):
    """x (B, N, 7) case rows -> (B, 10, NZ, NY, NX): wallDistance + 9 embedding channels (recipe UNet input)."""
    B = x.shape[0]
    wd = x[..., 5].float().reshape(B, 1, NZ, NY, NX)
    return torch.cat([wd, pe.expand(B, -1, -1, -1, -1)], 1)


def sample_valid(x, q, gen):
    """q uniform random valid points per case (with replacement) -> flat idx (B, q) long. Rejection on the mask."""
    out = []
    for b in range(x.shape[0]):
        m = x[b, :, 6] > 0.5
        got = []
        n = 0
        while n < q:
            c = torch.randint(0, N, (int(q * 2.8),), device=x.device, generator=gen)
            c = c[m[c]]
            got.append(c)
            n += c.numel()
        out.append(torch.cat(got)[:q])
    return torch.stack(out)


# ---------------------------------------------------------------- arm 1: PhysicsNeMo FNO (3D)
def build_fno(a):
    from physicsnemo.models.fno import FNO
    from physicsnemo.nn.module import spectral_layers as SL
    from physicsnemo.nn.module import fno_layers as FL

    if not getattr(
        SL.SpectralConv3d, "_fp32_fft", False
    ):  # cuFFT has no bf16: spectral path in fp32, rest bf16
        _orig = SL.SpectralConv3d.forward

        def fwd(self, x):
            with torch.autocast("cuda", enabled=False):
                return _orig(self, x.float())

        SL.SpectralConv3d.forward = fwd
        SL.SpectralConv3d._fp32_fft = True
    if a.act_ckpt and not getattr(FL.FNO3DEncoder, "_ckpt", False):

        def enc_fwd(
            self, x
        ):  # FNO3DEncoder.forward with each Fourier layer recomputed in backward (same math)
            if self.coord_features:
                x = torch.cat((x, self._meshgrid(list(x.shape), x.device)), dim=1)
            x = self.lift_network(x)
            x = F.pad(x, (0, self.pad[2], 0, self.pad[1], 0, self.pad[0]), mode=self.padding_type)
            L = len(self.conv_layers)
            for k, (conv, w) in enumerate(zip(self.conv_layers, self.spconv_layers)):
                last = k == L - 1
                f = lambda t, conv=conv, w=w, last=last: (
                    conv(t) + w(t) if last else self.activation_fn(conv(t) + w(t))
                )
                x = checkpoint(f, x, use_reentrant=False) if self.training else f(x)
            return x[..., : self.ipad[0], : self.ipad[1], : self.ipad[2]]

        FL.FNO3DEncoder.forward = enc_fwd
        FL.FNO3DEncoder._ckpt = True
    return FNO(
        in_channels=10,
        out_channels=5,
        decoder_layers=1,
        decoder_layer_size=a.fno_dec,
        dimension=3,
        latent_channels=a.width,
        num_fno_layers=a.layers,
        num_fno_modes=a.modes,
        padding=8,
        padding_type="constant",
        coord_features=True,
    )


# ---------------------------------------------------------------- arm 2: PhysicsNeMo Transolver (point set)
def build_transolver(a):
    from physicsnemo.models.transolver import Transolver

    # PhysicsNeMo external_aerodynamics transformer_models conf/model/transolver.yaml sizes (DrivAerML arm: 6.0M)
    return Transolver(
        functional_dim=10,
        out_dim=5,
        embedding_dim=3,
        n_layers=8,
        n_hidden=256,
        dropout=0.0,
        n_head=8,
        act="gelu",
        mlp_ratio=2,
        slice_num=a.slices,
        unified_pos=False,
        structured_shape=None,
        use_te=False,
        time_input=False,
        plus=False,
        activation_checkpointing=True,
    )


def tsv_feats(x, idx):
    """Transolver inputs at points: fx = [wallDistance, 9 embedding channels], embedding = xyz."""
    wd = torch.gather(x[..., 5], 1, idx).float().unsqueeze(-1)
    return torch.cat([wd, pe_points(idx)], -1), xyz_points(idx)


# ---------------------------------------------------------------- arm 3: ours, latent-grid AeroJEPA
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        from physicsnemo.models.unet.unet import Conv3DBlock

        self.a = Conv3DBlock(
            c,
            c,
            3,
            1,
            1,
            activation="gelu",
            normalization="groupnorm",
            normalization_args=dict(num_groups=min(8, c), num_channels=c),
        )
        self.b = Conv3DBlock(
            c,
            c,
            3,
            1,
            1,
            activation=None,
            normalization="groupnorm",
            normalization_args=dict(num_groups=min(8, c), num_channels=c),
        )

    def forward(self, x):
        return F.gelu(x + self.b(self.a(x)))


class Down(nn.Module):
    def __init__(self, ci, co, nres):
        super().__init__()
        self.conv = nn.Conv3d(ci, co, 2, 2)
        self.norm = nn.GroupNorm(min(8, co), co)
        self.res = nn.Sequential(*[ResBlock(co) for _ in range(nres)])

    def forward(self, x):
        return self.res(F.gelu(self.norm(self.conv(x))))


class Up(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        from physicsnemo.models.unet.unet import Conv3DBlock

        self.up = nn.ConvTranspose3d(ci, co, 2, 2)
        self.fuse = Conv3DBlock(
            2 * co,
            co,
            3,
            1,
            1,
            activation="gelu",
            normalization="groupnorm",
            normalization_args=dict(num_groups=min(8, co), num_channels=co),
        )
        self.res = ResBlock(co)

    def forward(self, x, skip):
        return self.res(self.fuse(torch.cat([self.up(x), skip], 1)))


class LatGrid(Module):
    """Geometry (wallDistance + embedding grid) -> latent lattice at `stride` (d channels), encoded once per case.
    Encoder: stride-2 patch convs down to stride 16, 2 global attention blocks over the stride-16 tokens (5x6x60),
    U-shaped back up to `stride` with skips, 1x1 head to d. Decoder: a query point reads the lattice by trilinear
    interpolation (one grid_sample), plus Fourier features of its position inside the lattice cell, the observed
    wallDistance and its gradient at the point, and the 9 embedding channels; an MLP gives the 5 fields."""

    def __init__(
        self,
        stride=8,
        d=32,
        widths=(32, 64, 128, 256),
        n_attn=2,
        hidden=256,
        dec_layers=4,
        n_freq=4,
        in_ch=10,
        decoder=True,
        jepa=False,
        query_wd=True,
        use_latent=True,
    ):
        # physicsnemo.Module: adds no state-dict keys. Flags as tested (datacenter/gpu/test_packaging.py,
        # results/datacenter/gpu/packaging/): fp16/bf16 autocast, CUDA-graph training step and torch.fx pass; TorchScript
        # fails (jaxtyping annotations in PhysicsNeMo's Conv3DBlock); ONNX/TRT/amp_cpu not tested -> False.
        super().__init__(
            meta=ModelMetaData(
                name="LatGrid", amp_gpu=True, bf16=True, cuda_graphs=True, torch_fx=True, jit=False
            )
        )
        assert stride in (4, 8, 16)
        self.stride, self.d = stride, d
        self.n_freq = min(n_freq, stride // 2)
        self.query_wd, self.use_latent = (
            query_wd,
            use_latent,
        )  # ablations: no wallDistance at the query / no latent
        c1, c2, c3, c4 = widths
        if use_latent:
            self.d1, self.d2, self.d3, self.d4 = (
                Down(in_ch, c1, 1),
                Down(c1, c2, 1),
                Down(c2, c3, 2),
                Down(c3, c4, 1),
            )
            self.attn = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(c4, 8, 4 * c4, 0.0, "gelu", batch_first=True, norm_first=True)
                    for _ in range(n_attn)
                ]
            )
            self.u3 = Up(c4, c3) if stride <= 8 else None
            self.u2 = Up(c3, c2) if stride <= 4 else None
            self.head = nn.Conv3d({16: c4, 8: c3, 4: c2}[stride], d, 1)
        if not decoder:
            return
        fin = (d if use_latent else 0) + 6 * self.n_freq + (4 if query_wd else 0) + 9
        layers = [nn.Linear(fin, hidden), nn.GELU()]
        for _ in range(dec_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(hidden, 5))
        self.register_buffer("freq", 2 * math.pi * torch.arange(1, self.n_freq + 1).float(), persistent=False)
        # optional JEPA objective, as PhysicsNeMo AeroJEPA: a target encoder sees the fields, the geometry lattice
        # must match its lattice (0.5 MSE + 0.5 cosine per token, no stop-gradient), SIGReg on the target tokens
        self.tgt = LatGrid(stride, d, widths, n_attn, in_ch=15, decoder=False) if jepa else None

    def encode(self, g):
        """g (B, 10, NZ, NY, NX) -> lattice (B, d, NZ/s, NY/s, NX/s)."""
        if not self.use_latent:
            return None
        h1 = self.d1(g)
        h2 = self.d2(h1)
        h3 = self.d3(h2)
        h4 = self.d4(h3)
        B, C, z, y, x = h4.shape
        t = h4.flatten(2).transpose(1, 2)
        for blk in self.attn:
            t = blk(t)
        h = t.transpose(1, 2).reshape(B, C, z, y, x)
        if self.u3 is not None:
            h = self.u3(h, h3)
        if self.u2 is not None:
            h = self.u2(h, h2)
        return self.head(h)

    @staticmethod
    def obs_grid(g):
        """observation channels read at query points: wallDistance and its gradient (per metre)."""
        wd = g[:, :1].float()
        gz, gy, gx = torch.gradient(
            wd, spacing=(float(D._D[2]), float(D._D[1]), float(D._D[0])), dim=(2, 3, 4)
        )
        return torch.cat([wd, gx, gy, gz], 1)

    def query_feats(self, lat, obs, idx):
        """lat (B, d, ...), obs (B, 4, NZ, NY, NX), idx (B, Q) flat -> (B, Q, fin) float32."""
        B, Q = idx.shape
        ix, iy, iz = ijk(idx)
        grid = torch.stack(
            [(2 * ix + 1).float() / NX - 1, (2 * iy + 1).float() / NY - 1, (2 * iz + 1).float() / NZ - 1], -1
        ).view(B, 1, 1, Q, 3)
        feats = []
        if self.use_latent:
            fl = F.grid_sample(lat.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
            feats.append(fl.view(B, self.d, Q).transpose(1, 2))
        t = (torch.stack([ix, iy, iz], -1).float() + 0.5) / self.stride - 0.5
        ang = (t - t.floor()).unsqueeze(-1) * self.freq  # (B, Q, 3, F)
        feats.append(torch.cat([ang.sin(), ang.cos()], -1).flatten(2))
        if self.query_wd:
            fo = F.grid_sample(obs, grid, mode="bilinear", padding_mode="border", align_corners=False)
            feats.append(fo.view(B, 4, Q).transpose(1, 2))
        feats.append(pe_points(idx))
        return torch.cat(feats, -1)

    def decode(self, lat, obs, idx):
        return self.mlp(self.query_feats(lat, obs, idx))

    def forward(self, g, idx):
        """encode + decode in one call (the DDP path: gradient sync is armed by the wrapper's forward)."""
        lat = self.encode(g)
        return self.decode(lat, self.obs_grid(g) if self.query_wd else None, idx), lat


# ---------------------------------------------------------------- data
class Store:
    """All training cases as one pinned float16 host tensor (n, N, 7); batches copied to the GPU per step."""

    def __init__(self, names):
        t = time.time()
        self.x = torch.empty((len(names), N, 7), dtype=torch.float16, pin_memory=True)
        for k, n in enumerate(names):
            self.x[k].copy_(torch.from_numpy(np.asarray(D.load("train", n))))
        log(f"store: {len(names)} cases pinned fp16 in {time.time() - t:.0f}s")

    def get(self, ids):
        return torch.stack([self.x[i].to(DEV, non_blocking=True) for i in ids])


class CompactStore:
    """Stage 2: the 700 training cases in /dev/shm/c768 (prep768.py: wallDistance fp16 [n, N], mask uint8 [n, N],
    targets at valid points fp16 [sum Nv, 5] + offsets), prefetched in the training order by a background thread into
    pinned memory; each case is rebuilt on the GPU as the same (N, 7) float16 rows the stage-1 Store gives."""

    def __init__(self, root, names, batch, epoch, offset, rank=0, world=1):
        self.W = np.load(f"{root}/wd.npy", mmap_mode="r")
        self.M = np.load(f"{root}/mask.npy", mmap_mode="r")
        self.T = np.load(f"{root}/tv.npy", mmap_mode="r")
        self.off = np.load(f"{root}/off.npy")
        assert json.load(open(f"{root}/names.json")) == list(names)
        self.batch, self.rank, self.world, self.q = batch, rank, world, queue.Queue(maxsize=6)
        threading.Thread(target=self.run, args=(epoch, offset), daemon=True).start()
        log(f"compact store: {len(names)} cases, {int(self.off[-1]):,} valid points")

    def fetch(self, k):
        w = torch.from_numpy(np.array(self.W[k])).pin_memory()
        m = torch.from_numpy(np.array(self.M[k])).pin_memory()
        t = torch.from_numpy(np.array(self.T[self.off[k] : self.off[k + 1]])).pin_memory()
        return w, m, t

    def run(self, e, off):
        n = len(self.off) - 1
        gb = self.batch * self.world  # global batch; this rank prefetches its own slice of each global batch
        spe = n // gb
        with ThreadPoolExecutor(self.batch) as ex:
            while True:
                order = epoch_order(e, n)
                for b in range(off, spe):
                    ids = order[
                        b * gb + self.rank * self.batch : b * gb + (self.rank + 1) * self.batch
                    ].tolist()
                    self.q.put((ids, list(ex.map(self.fetch, ids))))
                e, off = e + 1, 0

    def get(self, ids):
        got, cases = self.q.get()
        assert got == list(ids), (got, ids)
        xs = []
        for w, m, t in cases:
            x = torch.zeros((N, 7), dtype=torch.float16, device=DEV)
            mg = m.to(DEV, non_blocking=True)
            x[:, 5] = w.to(DEV, non_blocking=True)
            x[:, 6] = mg
            x[torch.nonzero(mg).squeeze(1), :5] = t.to(DEV, non_blocking=True)
            xs.append(x)
        return torch.stack(xs)


def epoch_order(e, n):
    idx = np.arange(n)
    np.random.default_rng(seed=1000 + e).shuffle(idx)
    return idx


# ---------------------------------------------------------------- per-arm train step and prediction
class Arm:
    def __init__(self, a):
        self.a = a
        self.pe = torch.from_numpy(pos_embed_zyx()).to(DEV)[None]
        torch.manual_seed(a.seed)
        if a.arm == "fno":
            self.model = build_fno(a)
        elif a.arm == "transolver":
            self.model = build_transolver(a)
        else:
            self.model = LatGrid(
                a.stride,
                a.d,
                n_attn=a.n_attn,
                hidden=a.hidden,
                dec_layers=a.dec_layers,
                jepa=bool(a.jepa),
                query_wd=bool(a.query_wd),
                use_latent=bool(a.use_latent),
            )
            if a.jepa:
                sys.path.insert(
                    0, "/content/superwing/physicsnemo/examples/cfd/external_aerodynamics/aerojepa"
                )
                from src.losses.sigreg import (
                    SIGReg,
                )  # the recipe's own regularizer (knots 17, 1024 projections)

                self.sigreg = SIGReg(knots=17, num_proj=1024).to(DEV)
                self.parts = {}
        self.model.to(DEV)
        self.ddp = None  # DistributedDataParallel wrapper (latgrid, torchrun only)
        self.gen = torch.Generator(device=DEV)
        self.gen.manual_seed(a.seed + RANK)  # point sampling differs per rank

    def loss(self, x):
        a, m = self.a, self.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.arm == "fno":
                B = x.shape[0]
                pred = m(grid_input(x, self.pe)).float()
                y = x[..., :5].float().transpose(1, 2).reshape(B, 5, NZ, NY, NX)
                mask = x[..., 6].float().reshape(B, 1, NZ, NY, NX)
                return F.mse_loss(y * mask, pred * mask)  # recipe train.py loss
            idx = sample_valid(x, a.queries, self.gen)
            y = torch.gather(x[..., :5], 1, idx.unsqueeze(-1).expand(-1, -1, 5)).float()
            if a.arm == "transolver":
                fx, emb = tsv_feats(x, idx)
                pred = m(fx, emb).float()
            else:
                g = grid_input(x, self.pe)
                if self.ddp is not None:
                    pred, lat = self.ddp(g, idx)
                    pred = pred.float()
                else:
                    lat = m.encode(g)
                    pred = m.decode(lat, m.obs_grid(g) if m.query_wd else None, idx).float()
                if a.jepa:
                    B = x.shape[0]
                    mask = x[..., 6].float().reshape(B, 1, NZ, NY, NX)
                    flow = x[..., :5].float().transpose(1, 2).reshape(B, 5, NZ, NY, NX) * mask
                    lt = m.tgt.encode(torch.cat([g, flow], 1)).float().flatten(2).transpose(1, 2)  # (B, T, d)
                    lp = lat.float().flatten(2).transpose(1, 2)
                    latent = 0.5 * F.mse_loss(lp, lt) + 0.5 * (1 - F.cosine_similarity(lp, lt, dim=-1)).mean()
                    tok = lt.reshape(
                        -1, lt.shape[-1]
                    )  # 8,192 random target tokens per step: full SIGReg over
                    tok = tok[
                        torch.randint(0, tok.shape[0], (8192,), device=DEV, generator=self.gen)
                    ]  # 28,800 = 2 GB
                    sig = self.sigreg(tok[None])
                    rec = F.mse_loss(pred, y)
                    self.parts = dict(recon=rec.detach(), latent=latent.detach(), sigreg=sig.detach())
                    return rec + a.jepa_latent * latent + a.jepa_sig * sig
            return F.mse_loss(pred, y)  # masked MSE = MSE over valid points

    @torch.no_grad()
    def predict(self, x, idx, chunk=None):
        """x (1, N, 7) float32 case on GPU, idx (Q,) flat valid indices -> (Q, 5) float32 normalized."""
        a, m = self.a, self.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.arm == "fno":
                out = m(grid_input(x, self.pe))[0].flatten(1)  # (5, N)
                return out[:, idx].T.float()
            if a.arm == "transolver":
                outs = []
                n = idx.numel()
                ch = -(-n // -(-n // (chunk or a.queries)))  # equal-size chunks of at most a.queries
                for s in range(0, n, ch):  # each chunk is a random point set, as in training
                    j = idx[s : s + ch][None]
                    fx, emb = tsv_feats(x, j)
                    outs.append(m(fx, emb)[0].float())
                return torch.cat(outs)
            g = grid_input(x, self.pe)
            lat, obs = m.encode(g), (m.obs_grid(g) if m.query_wd else None)
            ch = chunk or 1 << 20
            return torch.cat(
                [m.decode(lat, obs, idx[s : s + ch][None])[0].float() for s in range(0, idx.numel(), ch)]
            )

    def full_order(self, vi, seed):
        """Transolver sees random point sets: evaluate all valid points as a seeded random partition."""
        if self.a.arm != "transolver":
            return vi, None
        g = torch.Generator(device=vi.device)
        g.manual_seed(seed)
        p = torch.randperm(vi.numel(), device=vi.device, generator=g)
        return vi[p], p


@torch.no_grad()
def validate(arm, vpts, names, split="val", swap=False):
    """swap (latent-grid only): decode case k from case (k+1)'s lattice, its own query features (latent-swap test)."""
    arm.model.eval()
    rows = []
    lats = None
    if swap:
        lats = []
        for name in names:
            x = torch.from_numpy(np.array(D.load(split, name))).to(DEV)[None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lats.append(arm.model.encode(grid_input(x, arm.pe)))
    for k, name in enumerate(names):
        x = torch.from_numpy(np.array(D.load(split, name))).to(DEV)[None]
        si = torch.from_numpy(vpts[name]).to(DEV)
        if arm.a.arm == "transolver":
            order, p = arm.full_order(si, 7 + k)
            pr = torch.empty((si.numel(), 5), device=DEV)
            pr[p] = arm.predict(x, order)
        elif swap:
            m = arm.model
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = grid_input(x, arm.pe)
                pr = m.decode(lats[(k + 1) % len(names)], m.obs_grid(g) if m.query_wd else None, si[None])[
                    0
                ].float()
        else:
            pr = arm.predict(x, si)
        row = {"case": name}
        row.update({"s/" + kk: v for kk, v in D.field_metrics(pr, x[0, si, :5]).items()})
        mae = ((pr - x[0, si, :5]).abs() * torch.as_tensor(D.CH_STD, device=DEV, dtype=torch.float32)).mean(0)
        row.update({f"s/MAE_{f}": float(mae[c]) for c, f in enumerate(D.FIELDS)})
        rows.append(row)
        del x
    arm.model.train()
    return D.mean_rows(rows), rows


@torch.no_grad()
def dump_and_cost(arm, vpts, names, out_dir, conf, st):
    """Final weights -> SCORER.md prediction files + cost numbers (cuda-synced, after warm-up)."""
    arm.model.eval()
    os.makedirs(f"{out_dir}/full", exist_ok=True)
    os.makedirs(f"{out_dir}/sample", exist_ok=True)
    t_full = []
    for k, name in enumerate(names):
        x = torch.from_numpy(np.array(D.load("val", name))).to(DEV)[None]
        vi = torch.nonzero(x[0, :, 6] > 0.5).squeeze(1)
        si = torch.from_numpy(vpts[name]).to(DEV)
        torch.cuda.synchronize()
        t = time.perf_counter()
        order, p = arm.full_order(vi, 7 + k)
        pv = arm.predict(x, order)
        if p is not None:
            tmp = torch.empty_like(pv)
            tmp[p] = pv
            pv = tmp
        full = torch.zeros((N, 5), dtype=torch.float16, device=DEV)
        full[vi] = pv.half()
        full = full.cpu().numpy()
        torch.cuda.synchronize()
        t_full.append(time.perf_counter() - t)
        if (
            arm.a.arm == "transolver"
        ):  # sample points as their own random set (same as training-time validation)
            order, p = arm.full_order(si, 7 + k)
            ps = torch.empty((si.numel(), 5), device=DEV)
            ps[p] = arm.predict(x, order)
            ps = ps.half().cpu().numpy()
        elif arm.a.arm == "latgrid":
            ps = arm.predict(x, si).half().cpu().numpy()
        else:
            ps = full[vpts[name]]
        np.save(f"{out_dir}/full/{name}.npy", full)
        np.save(f"{out_dir}/sample/{name}.npy", ps)
        del x
    # 1M random valid queries on case 0, output on the host; peak memory of that call
    x = torch.from_numpy(np.array(D.load("val", names[0]))).to(DEV)[None]
    vi = torch.nonzero(x[0, :, 6] > 0.5).squeeze(1)
    g = torch.Generator(device="cpu").manual_seed(0)
    q = vi[torch.randperm(vi.numel(), generator=g)[:1_000_000].to(DEV)]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ts, te, td = [], [], []
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter()
        o = arm.predict(x, q).cpu()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        if arm.a.arm == "latgrid":  # split: encode once per geometry, then decode cost per 1M queries
            with torch.autocast("cuda", dtype=torch.bfloat16):
                torch.cuda.synchronize()
                t = time.perf_counter()
                gg = grid_input(x, arm.pe)
                lat = arm.model.encode(gg)
                obs = arm.model.obs_grid(gg) if arm.model.query_wd else None
                torch.cuda.synchronize()
                te.append(time.perf_counter() - t)
                t = time.perf_counter()
                arm.model.decode(lat, obs, q[None]).float().cpu()
                torch.cuda.synchronize()
                td.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30
    cost = dict(
        ms_1M_queries=1e3 * float(np.median(ts[1:])),
        ms_full_field=1e3 * float(np.median(t_full[1:])),
        peak_inference_GiB=peak,
        n_queries=int(o.shape[0]),
    )
    if te:
        cost.update(encode_ms=1e3 * float(np.median(te[1:])), decode_ms_per_1M=1e3 * float(np.median(td[1:])))
    notes = (
        conf["arm_desc"]
        + f"; final weights at step {st['step']}; ms_1M_queries = end to end (inputs on GPU, "
        "output on host), median of 3 after warm-up; ms_full_field = every valid point of one case, median over cases 2-24"
    )
    meta = dict(
        arm=conf["run"],
        params=conf["params"],
        train_minutes=st["train_sec"] / 60,
        notes=notes,
        step=st["step"],
        **cost,
        **{
            k: conf[k]
            for k in ("latent_numbers", "field_numbers_valid_mean", "compression_vs_valid_field")
            if k in conf
        },
    )
    json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
    arm.model.train()
    return meta


# ---------------------------------------------------------------- main
def lr_at(frac, base):
    if frac < 0.01:
        return base * max(frac / 0.01, 0.02)
    p = min(1.0, (frac - 0.01) / 0.99)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    global DEV, RANK, WORLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["fno", "transolver", "latgrid"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--val-min", type=float, default=15.0)
    ap.add_argument("--ckpt-min", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--queries", type=int, default=262144, help="point arms: valid points per case per step")
    # fno
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--modes", type=int, nargs=3, default=[8, 12, 36], help="z y x")
    ap.add_argument("--fno-dec", type=int, default=128)
    ap.add_argument("--act-ckpt", type=int, default=1)
    # transolver
    ap.add_argument("--slices", type=int, default=512)
    # latgrid
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument(
        "--d", "--latent-d", dest="d", type=int, default=32
    )  # --latent-d: torchrun rejects --d as ambiguous
    ap.add_argument("--n-attn", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--jepa", type=int, default=0, help="latgrid: add the AeroJEPA latent loss + SIGReg")
    ap.add_argument(
        "--query-wd", type=int, default=1, help="latgrid: wallDistance + gradient read at the query"
    )
    ap.add_argument(
        "--use-latent", type=int, default=1, help="latgrid: 0 = decoder on position + query features only"
    )
    ap.add_argument("--split768", type=int, default=0, help="stage 2: split768.json (700 train / 68 val)")
    ap.add_argument("--jepa-latent", type=float, default=1.0)
    ap.add_argument("--jepa-sig", type=float, default=1e-3)
    ap.add_argument("--probe", type=int, default=0, help="time N steps on random cases, print memory, exit")
    ap.add_argument("--no-dump", action="store_true")
    ap.add_argument(
        "--bench-steps",
        type=int,
        default=0,
        help="time N training steps (median after 10), print BENCH, exit",
    )
    ap.add_argument(
        "--eval-only",
        default="",
        choices=["", "sel768", "val768", "val24"],
        help="score last.pt on a split (sample points), write eval_<split>.json, exit",
    )
    ap.add_argument(
        "--swap", type=int, default=0, help="with --eval-only, latent-grid: also the latent-swap test"
    )
    a = ap.parse_args()
    ddp = "LOCAL_RANK" in os.environ  # launched by torchrun: PhysicsNeMo DistributedManager + DDP (latgrid)
    if ddp:
        import datetime
        import torch.distributed as dist
        from physicsnemo.distributed import DistributedManager

        assert a.arm == "latgrid" and not a.jepa, "DDP path: latgrid without the JEPA target encoder"
        DistributedManager.initialize(
            timeout=datetime.timedelta(hours=2)
        )  # rank 0 validates/dumps while others wait
        dm = DistributedManager()
        DEV, RANK, WORLD = dm.device, dm.rank, dm.world_size
        torch.cuda.set_device(DEV)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    run = os.path.basename(a.out.rstrip("/"))
    os.makedirs(a.out, exist_ok=True)
    if a.split768:
        D.SPLIT = "/content/datacenter/meta/split768.json"
        D.VAL_POINTS = "/content/datacenter/meta/val_points768.npz"
        D.CACHE = "/dev/shm/dc768"
        assert os.path.exists(D.VAL_POINTS) and os.path.exists("/dev/shm/c768/DONE"), "run prep768.py first"
        assert os.path.exists("/content/datacenter/meta/sel_points768.npz"), "run prep768.py first"
    names = D.split_names("train")
    vnames = D.split_names("val")
    arm = Arm(a)
    model = arm.model
    nparam = sum(p.numel() for p in model.parameters())
    tgt = getattr(model, "tgt", None)
    n_train_only = sum(p.numel() for p in tgt.parameters()) if tgt is not None else 0
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    desc = {
        "fno": f"PhysicsNeMo FNO 3D, width {a.width}, {a.layers} Fourier layers, modes z/y/x {a.modes}, padding 8, "
        f"coord features, decoder {a.fno_dec}; full grid, recipe masked MSE; FFT in fp32, rest bf16",
        "transolver": f"PhysicsNeMo Transolver (transformer_models YAML sizes: 8 layers, 256 hidden, 8 heads, "
        f"mlp 2, {a.slices} slices), activation checkpointing, {a.queries} random valid points per "
        f"step; evaluation on all valid points as random sets of {a.queries}",
        "latgrid": f"latent-grid AeroJEPA (ours): conv/attention encoder -> lattice stride {a.stride} x d {a.d}; "
        f"point decoder = trilinear lattice read + in-cell Fourier + wallDistance and gradient at the "
        f"query + 9 embedding channels -> MLP {a.dec_layers}x{a.hidden}; {a.queries} random valid "
        f"points per case per step",
    }[a.arm]
    if a.arm == "latgrid" and not (a.query_wd and a.use_latent):
        desc += f"; ABLATION: wallDistance at query {'on' if a.query_wd else 'OFF'}, latent {'on' if a.use_latent else 'OFF'}"
    if a.split768:
        desc += (
            "; stage 2: 666 training cases (split768.json), progress validation on the 34 model-selection cases, "
            "the 68 val cases predicted once at the end"
        )
    if ddp:
        desc += (
            f"; DDP over {WORLD} GPUs (PhysicsNeMo DistributedManager), global batch {a.batch * WORLD} cases"
        )
    if a.arm == "latgrid" and a.jepa:
        desc += (
            f"; + AeroJEPA objective: target encoder on [inputs, fields] ({n_train_only} params, training only), "
            f"latent loss 0.5 MSE + 0.5 cosine x {a.jepa_latent}, recipe SIGReg x {a.jepa_sig} on 8,192 random target tokens per step"
        )
    conf = dict(
        run=run,
        arm=a.arm,
        arm_desc=desc,
        params=nparam - n_train_only,
        params_training=nparam,
        args=vars(a),
        n_train=len(names),
        n_val=len(vnames),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    if a.arm == "latgrid":
        s = a.stride
        lat_n = a.d * (NZ // s) * (NY // s) * (NX // s) if a.use_latent else 0
        conf.update(
            latent_numbers=lat_n,
            latent_shape=[a.d, NZ // s, NY // s, NX // s],
            field_numbers_valid_mean=None,
            field_numbers_grid=5 * N,
        )
    log(json.dumps({k: conf[k] for k in ("run", "arm", "params")}), desc)

    if a.probe:
        store_x = torch.from_numpy(
            np.stack([np.asarray(D.load("train", names[i])) for i in range(a.batch)])
        ).half()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for i in range(a.probe):
            x = store_x.to(DEV)
            torch.cuda.synchronize()
            t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = arm.loss(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            opt.step()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
            log(f"probe step {i} loss {float(loss):.4f} {ts[-1] * 1e3:.0f} ms")
        print(
            json.dumps(
                dict(
                    PROBE=run,
                    params=nparam,
                    ms=float(np.median(ts[1:])) * 1e3,
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                )
            ),
            flush=True,
        )
        return

    if a.eval_only:
        if a.eval_only != "val24":
            D.SPLIT, D.CACHE = "/content/datacenter/meta/split768.json", "/dev/shm/dc768"
        sp_name = "sel" if a.eval_only == "sel768" else "val"
        pts = {"sel768": "sel_points768", "val768": "val_points768", "val24": "val_points"}[a.eval_only]
        z = np.load(
            os.path.join(D.CACHE, "val_points.npz")
            if a.eval_only == "val24"
            else f"/content/datacenter/meta/{pts}.npz"
        )
        enames = D.split_names(sp_name)
        epts = {k: z[k] for k in enames}
        ck = torch.load(f"{a.out}/last.pt", map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"])
        res = {}
        for sw in [0, 1] if a.swap else [0]:
            m, rows = validate(arm, epts, enames, sp_name, swap=bool(sw))
            res["swap" if sw else "own"] = dict(mean=m, rows=rows)
            log(
                "EVAL",
                a.eval_only,
                "swap" if sw else "own",
                json.dumps(D.headline(m, "s/")),
                "MAE_T",
                round(m["s/MAE_T"], 4),
            )
        json.dump(
            dict(run=run, split=a.eval_only, step=ck["state"]["step"], n=len(enames), **res),
            open(f"{a.out}/eval_{a.eval_only}{'_swap' if a.swap else ''}.json", "w"),
            indent=1,
        )
        return

    vpts = D.val_points()
    if a.split768:  # progress curve on the 34 model-selection cases; the 68 val cases only in the final dump
        z = np.load("/content/datacenter/meta/sel_points768.npz")
        pv_split, pv_names = "sel", D.split_names("sel")
        pv_pts = {k: z[k] for k in pv_names}
    else:
        pv_split, pv_names, pv_pts = "val", vnames, vpts
    if a.arm == "latgrid" and RANK == 0 and not a.bench_steps:
        nv = [int((np.asarray(D.load("val", n)[:, 6]) > 0.5).sum()) for n in vnames]
        conf["field_numbers_valid_mean"] = 5 * float(np.mean(nv))
        conf["compression_vs_valid_field"] = conf["field_numbers_valid_mean"] / max(1, conf["latent_numbers"])
    if RANK == 0:
        json.dump(conf, open(f"{a.out}/config.json", "w"), indent=1)
    last = f"{a.out}/last.pt"
    st = dict(step=0, epoch=0, offset=0, train_sec=0.0, last_val=0.0, hist=[], done=False)
    if os.path.exists(last):
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        gs = ck["rng"].get("gens")  # per-rank point-sampling generators
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        arm.gen.set_state((gs[RANK] if gs and len(gs) == WORLD else ck["rng"]["gen"]).cpu())
        log("RESUME", {k: st[k] for k in ("step", "epoch", "offset", "train_sec")})
    budget, val_s, ck_s = a.budget_min * 60, a.val_min * 60, a.ckpt_min * 60
    GB = a.batch * WORLD  # global batch: same epoch order on every rank, rank r takes its slice
    steps_per_epoch = len(names) // GB
    if ddp:
        arm.ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[DEV.index], broadcast_buffers=False
        )

    def save(coll=True):
        gens = [arm.gen.get_state()]
        if ddp and coll:  # collective: every rank's generator into the checkpoint, rank 0 writes, others wait
            gens = [None] * WORLD
            dist.all_gather_object(gens, arm.gen.get_state())
        if RANK == 0:
            obj = dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                state=st,
                rng=dict(torch=torch.get_rng_state(), gen=gens[0], gens=gens),
            )
            torch.save(obj, last + ".tmp")
            os.replace(last + ".tmp", last)
        if ddp and coll:
            dist.barrier()

    def do_val():
        if RANK == 0:
            t = time.time()
            m, rows = validate(arm, pv_pts, pv_names, pv_split)
            m.update(
                step=st["step"],
                epoch=st["step"] / steps_per_epoch,
                train_sec=round(st["train_sec"], 1),
                eval_sec=round(time.time() - t, 1),
                split=pv_split,
            )
            st["hist"].append(m)
            log(
                "VAL",
                json.dumps(
                    dict(
                        step=st["step"],
                        split=pv_split,
                        train_min=round(st["train_sec"] / 60, 1),
                        MAE_T_C=round(m["s/MAE_T"], 4),
                        **D.headline(m, "s/"),
                    )
                ),
            )
            json.dump(
                dict(
                    conf=conf,
                    latest=m,
                    hist=st["hist"],
                    per_case_latest=rows,
                    peak_train_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    step_ms_median=st.get("step_ms"),
                    final=st["train_sec"] >= budget,
                ),
                open(f"{a.out}/metrics.json.tmp", "w"),
                indent=1,
            )
            os.replace(f"{a.out}/metrics.json.tmp", f"{a.out}/metrics.json")
        st["last_val"] = st["train_sec"]
        save()

    if st["train_sec"] < budget:
        store = (
            CompactStore("/dev/shm/c768", names, a.batch, st["epoch"], st["offset"], RANK, WORLD)
            if a.split768
            else Store(names)
        )
        logf = open(f"{a.out}/train.jsonl" if RANK == 0 else os.devnull, "a")
        torch.cuda.reset_peak_memory_stats()
        model.train()
        clock = (
            (lambda: st["train_sec"]) if ddp else time.time
        )  # DDP: checkpoint timing collective via train_sec
        last_ck, ms = clock(), []
        while st["train_sec"] < budget:
            order = epoch_order(st["epoch"], len(names))
            b = st["offset"]
            ids = order[b * GB + RANK * a.batch : b * GB + (RANK + 1) * a.batch].tolist()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            x = store.get(ids)
            for g in opt.param_groups:
                g["lr"] = lr_at(st["train_sec"] / budget, a.lr)
            opt.zero_grad(set_to_none=True)
            loss = arm.loss(x)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t1
            if ddp:  # every rank adds the slowest rank's step time, so budget/val/ckpt decisions agree
                tt = torch.tensor([dt, 0.0 if math.isfinite(float(loss)) else 1.0], device=DEV)
                dist.all_reduce(tt, op=dist.ReduceOp.MAX)
                dt = float(tt[0])
                if tt[1] > 0:
                    log("NONFINITE loss (some rank): stop")
                    save()
                    sys.exit(3)
            st["train_sec"] += dt
            st["step"] += 1
            st["epoch"], st["offset"] = (
                (st["epoch"], b + 1) if b + 1 < steps_per_epoch else (st["epoch"] + 1, 0)
            )
            ms.append(dt * 1e3)
            if st["step"] % 20 == 0 or len(ms) <= 3:
                st["step_ms"] = float(np.median(ms[-200:]))
                rec = dict(
                    step=st["step"],
                    loss=float(loss),
                    gnorm=float(gn),
                    **{k: float(v) for k, v in getattr(arm, "parts", {}).items()},
                    lr=opt.param_groups[0]["lr"],
                    ms=dt * 1e3,
                    train_sec=round(st["train_sec"], 1),
                    epoch=st["epoch"],
                    peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                )
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                if st["step"] % 100 == 0 or len(ms) <= 3:
                    log("step", json.dumps(rec))
                if not math.isfinite(float(loss)):
                    log("NONFINITE loss: stop")
                    save()
                    sys.exit(3)
            if a.bench_steps and len(ms) >= a.bench_steps:
                med = float(np.median(ms[10:]))
                log(
                    "BENCH",
                    json.dumps(
                        dict(
                            world=WORLD,
                            per_gpu_batch=a.batch,
                            queries=a.queries,
                            steps=len(ms) - 10,
                            ms=round(med, 1),
                            samples_per_s=GB * a.queries / (med / 1e3),
                        )
                    ),
                )
                return
            if st["train_sec"] - st["last_val"] >= val_s:
                do_val()
                last_ck = clock()
            elif clock() - last_ck >= ck_s:
                save()
                last_ck = clock()
        log(f"TRAIN_DONE step={st['step']} train_sec={st['train_sec']:.1f}")
        del store
        do_val()
    if a.no_dump or RANK != 0:  # final dump and cost on rank 0 only
        return
    if not os.path.exists(f"{a.out}/predictions/meta.json"):
        meta = dump_and_cost(arm, vpts, vnames, f"{a.out}/predictions", conf, st)
        log("DUMPED", json.dumps(meta))
    st["done"] = True
    save(coll=False)
    log("DONE")


if __name__ == "__main__":
    main()
