"""Mass-conservation residual div(u) on the Datacenter-CFD voxel grid as NVIDIA Warp kernels, differentiable and
bridged to PyTorch zero-copy, so any voxel-grid model (the PhysicsNeMo recipe UNet) can be scored and optimized on it.

Definition (the same in every implementation here: Warp, NumPy float64, PyTorch reference, conv3d, slicing).
Grid NX x NY x NZ = 960 x 96 x 80 along (x, y, z), spacing h = dc_common._D = (40/959, 4/95, 3.2/79) m. A voxel is
valid when vtkValidPointMask == 1 (fluid). A neighbour p +- e_a is "valid" when it is inside the grid AND valid.
For every valid voxel p and axis a, with u_a the velocity component along a:
    both p+e_a and p-e_a valid:  D_a(p) = (u_a(p+e_a) - u_a(p-e_a)) / (2 h_a)   central, 2nd order
    only p+e_a valid:            D_a(p) = (u_a(p+e_a) - u_a(p)) / h_a           forward, 1st order
    only p-e_a valid:            D_a(p) = (u_a(p) - u_a(p-e_a)) / h_a           backward, 1st order
    neither valid:               D_a(p) = 0, and p is FLAGGED on axis a (counted and reported)
    div(p) = D_x(p) + D_y(p) + D_z(p) at valid p;  div = 0 at invalid p.
    E = (1 / N_valid) * sum over valid p of div(p)^2       (one E per sample; the scalar loss is E.mean() over a batch)
Velocity at invalid voxels is never read, so dE/du is exactly 0 there (a model's output inside racks is free).
Units: the cached arrays hold the dataset's normalized U (U_phys = 1.3656 U + 1.598, one std for all three components,
dc_common.CH_STD), so div_phys = 1.3656 div_norm [1/s] and E_phys = 1.3656^2 E_norm [1/s^2].

Layout: velocity u is (B, 3, NX, NY, NZ), i.e. the UNet output's first three channels `pred[:, :3]` exactly as
train_dc_unet.split_io / the model produce them ((B, 5, NX, NY, NZ), channels Ux, Uy, Uz, T, p, x-major). Any strides
work (wp.from_torch keeps them), so `pred[:, :3]` is passed without a copy. The mask is (NX,NY,NZ), (B,NX,NY,NZ) or
(B,1,NX,NY,NZ) (split_io's mask). `from_flat` turns a cached (7372800, 7) array into that layout.

Warp side. The mask is compiled once per geometry into one uint8 "stencil code" per voxel (bit 6 = voxel valid; per axis a,
bit 2a = minus neighbour valid, bit 2a+1 = plus neighbour valid). The forward kernel (one thread per voxel) reads the code
and the velocities it needs and writes div. Two backward passes, selectable:
  "gather": a hand-written adjoint. div is linear in u, so dE/du = D^T (dE/ddiv); each thread computes D^T at its own
            voxel by reading the codes and upstream gradients of itself and its 6 neighbours, then writes its 3 gradient
            entries once: no atomics, no zero-fill.
  "auto":   Warp's generated adjoint of the forward kernel (wp.launch(adjoint=True), the same code wp.Tape replays):
            every array read in the forward becomes an atomic add into the gradient buffer in the reverse pass, so it
            needs a zero-filled buffer and does ~9 atomics per valid voxel.
Usage:
    res = MassResidual(mask)                    # once per case
    E = res.energy(pred[:, :3])                 # (B,), differentiable
    E.mean().backward()
CLI (box): python warp_residual.py numpy_ref | gpu | table   (see main()).
"""

import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "models", "rooms"))
import dc_common as D  # noqa: E402

import warp as wp  # noqa: E402

wp.config.quiet = True
NX, NY, NZ = D.NX, D.NY, D.NZ
H = tuple(float(h) for h in D._D)  # (hx, hy, hz) metres
U_STD = float(D.CH_STD[0])  # normalized -> physical velocity scale (div scales by this, E by its square)
VALID_BIT = 64


# ----------------------------------------------------------------------------------------------- Warp kernels
@wp.kernel
def stencil_code_kernel(mask: wp.array3d(dtype=wp.float32), code: wp.array3d(dtype=wp.uint8)):
    i, j, k = wp.tid()
    nx = mask.shape[0]
    ny = mask.shape[1]
    nz = mask.shape[2]
    c = int(0)
    if mask[i, j, k] > 0.5:
        c = 64
        if i > 0:
            if mask[i - 1, j, k] > 0.5:
                c = c | 1
        if i < nx - 1:
            if mask[i + 1, j, k] > 0.5:
                c = c | 2
        if j > 0:
            if mask[i, j - 1, k] > 0.5:
                c = c | 4
        if j < ny - 1:
            if mask[i, j + 1, k] > 0.5:
                c = c | 8
        if k > 0:
            if mask[i, j, k - 1] > 0.5:
                c = c | 16
        if k < nz - 1:
            if mask[i, j, k + 1] > 0.5:
                c = c | 32
    code[i, j, k] = wp.uint8(c)


@wp.kernel
def div_kernel(
    u: wp.array4d(dtype=Any),
    code: wp.array3d(dtype=wp.uint8),
    ihx: Any,
    ihy: Any,
    ihz: Any,
    div: wp.array3d(dtype=Any),
):
    """div at every voxel (0 at invalid ones). Generic: float32 or float64 (u, ih*, div share one dtype)."""
    i, j, k = wp.tid()
    cd = int(code[i, j, k])
    half = type(ihx)(0.5)
    d = type(ihx)(0.0)
    if cd >= 64:
        # x: Ux
        u0 = u[0, i, j, k]
        up = u0
        um = u0
        w = ihx
        if (cd & 2) != 0:
            up = u[0, i + 1, j, k]
        if (cd & 1) != 0:
            um = u[0, i - 1, j, k]
        if (cd & 3) == 3:
            w = ihx * half
        d = d + (up - um) * w
        # y: Uy
        v0 = u[1, i, j, k]
        vp = v0
        vm = v0
        wy = ihy
        if (cd & 8) != 0:
            vp = u[1, i, j + 1, k]
        if (cd & 4) != 0:
            vm = u[1, i, j - 1, k]
        if (cd & 12) == 12:
            wy = ihy * half
        d = d + (vp - vm) * wy
        # z: Uz
        s0 = u[2, i, j, k]
        sp = s0
        sm = s0
        wz = ihz
        if (cd & 32) != 0:
            sp = u[2, i, j, k + 1]
        if (cd & 16) != 0:
            sm = u[2, i, j, k - 1]
        if (cd & 48) == 48:
            wz = ihz * half
        d = d + (sp - sm) * wz
    div[i, j, k] = d


@wp.func
def _self_coef(b: int, ih: Any):
    """d D_a(p) / d u_a(p) for axis bits b = (plus << 1) | minus: forward -1/h, backward +1/h, central or none 0."""
    c = ih - ih
    if b == 2:
        c = -ih
    if b == 1:
        c = ih
    return c


@wp.kernel
def div_adjoint_gather_kernel(
    g: wp.array3d(dtype=Any),
    code: wp.array3d(dtype=wp.uint8),
    ihx: Any,
    ihy: Any,
    ihz: Any,
    gu: wp.array4d(dtype=Any),
):
    """Hand-written adjoint: gu[a, p] = sum_q g[q] d div(q) / d u_a(p), q in {p, p - e_a, p + e_a}. Writes every entry."""
    i, j, k = wp.tid()
    cd = int(code[i, j, k])
    half = type(ihx)(0.5)
    gx = type(ihx)(0.0)
    gy = type(ihx)(0.0)
    gz = type(ihx)(0.0)
    if cd >= 64:
        g0 = g[i, j, k]
        gx = _self_coef(cd & 3, ihx) * g0
        gy = _self_coef((cd >> 2) & 3, ihy) * g0
        gz = _self_coef((cd >> 4) & 3, ihz) * g0
        # q = p - e_a is valid (bit set) and has p as its valid plus neighbour: central -> +ih/2, forward -> +ih
        if (cd & 1) != 0:
            qm = int(code[i - 1, j, k]) & 3
            gx = gx + wp.where(qm == 3, ihx * half, ihx) * g[i - 1, j, k]
        if (cd & 2) != 0:
            qp = int(code[i + 1, j, k]) & 3
            gx = gx - wp.where(qp == 3, ihx * half, ihx) * g[i + 1, j, k]
        if (cd & 4) != 0:
            rm = (int(code[i, j - 1, k]) >> 2) & 3
            gy = gy + wp.where(rm == 3, ihy * half, ihy) * g[i, j - 1, k]
        if (cd & 8) != 0:
            rp = (int(code[i, j + 1, k]) >> 2) & 3
            gy = gy - wp.where(rp == 3, ihy * half, ihy) * g[i, j + 1, k]
        if (cd & 16) != 0:
            tm = (int(code[i, j, k - 1]) >> 4) & 3
            gz = gz + wp.where(tm == 3, ihz * half, ihz) * g[i, j, k - 1]
        if (cd & 32) != 0:
            tp = (int(code[i, j, k + 1]) >> 4) & 3
            gz = gz - wp.where(tp == 3, ihz * half, ihz) * g[i, j, k + 1]
    gu[0, i, j, k] = gx
    gu[1, i, j, k] = gy
    gu[2, i, j, k] = gz


# ----------------------------------------------------------------------------------------------- PyTorch bridge
_WTYPE = {torch.float32: wp.float32, torch.float64: wp.float64}
_STREAMS = {}


def _stream(t):
    if t.device.type != "cuda":
        return None
    s = torch.cuda.current_stream(t.device)
    key = (t.device.index, s.cuda_stream)
    if key not in _STREAMS:
        _STREAMS[key] = wp.stream_from_torch(s)
    return _STREAMS[key]


def _w(t):
    """zero-copy Warp view of a torch tensor (shape and strides kept; no grad buffer attached)."""
    return wp.from_torch(t, requires_grad=False)


def _launch(kernel, t, dim, inputs, outputs, adj_inputs=(), adj_outputs=(), adjoint=False):
    """Launch on the device and current PyTorch stream of tensor t (no extra synchronization)."""
    st = _stream(t)
    wp.launch(
        kernel,
        dim=dim,
        inputs=inputs,
        outputs=outputs,
        adj_inputs=list(adj_inputs),
        adj_outputs=list(adj_outputs),
        adjoint=adjoint,
        device=None if st else "cpu",
        stream=st,
    )


def _batched_mask(mask):
    m = torch.as_tensor(mask)
    if m.dim() == 5:
        m = m[:, 0]
    if m.dim() == 3:
        m = m[None]
    assert m.dim() == 4, m.shape
    return m


def stencil_codes(mask):
    """mask (NX,NY,NZ) | (B,NX,NY,NZ) | (B,1,NX,NY,NZ), any dtype, 1 = fluid -> uint8 codes (B,NX,NY,NZ) (Warp kernel)."""
    m = _batched_mask(mask).to(torch.float32).contiguous()
    code = torch.empty(m.shape, dtype=torch.uint8, device=m.device)
    for b in range(m.shape[0]):
        _launch(stencil_code_kernel, m, m.shape[1:], [_w(m[b])], [_w(code[b])])
    return code


def code_stats(code):
    """Per sample: valid count, per-axis stencil class counts, flagged (valid but an axis has no valid neighbour)."""
    c = code.to(torch.int32)
    valid = c >= VALID_BIT
    out = []
    for b in range(c.shape[0]):
        r = {"n_valid": int(valid[b].sum())}
        any_flag = torch.zeros_like(valid[b])
        any_onesided = torch.zeros_like(valid[b])
        for a, ax in enumerate("xyz"):
            s = (c[b] >> (2 * a)) & 3
            r[f"central_{ax}"] = int((valid[b] & (s == 3)).sum())
            r[f"onesided_{ax}"] = int((valid[b] & ((s == 1) | (s == 2))).sum())
            r[f"flagged_{ax}"] = int((valid[b] & (s == 0)).sum())
            any_flag |= valid[b] & (s == 0)
            any_onesided |= valid[b] & ((s == 1) | (s == 2))
        r["flagged_any"] = int(any_flag.sum())
        r["onesided_any"] = int(any_onesided.sum())
        out.append(r)
    return out


class _WarpDiv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, code, ih, mode):
        wt = _WTYPE[u.dtype]
        ihw = [wt(x) for x in ih]
        div = torch.empty((u.shape[0],) + tuple(u.shape[2:]), dtype=u.dtype, device=u.device)
        for b in range(u.shape[0]):
            _launch(div_kernel, u, div.shape[1:], [_w(u[b]), _w(code[b]), *ihw], [_w(div[b])])
        ctx.save_for_backward(u, code, div)
        ctx.ih, ctx.mode = ih, mode
        return div

    @staticmethod
    def backward(ctx, g):
        u, code, div = ctx.saved_tensors
        wt = _WTYPE[u.dtype]
        ihw = [wt(x) for x in ctx.ih]
        g = g.contiguous()
        if ctx.mode == "gather":
            gu = torch.empty(u.shape, dtype=u.dtype, device=u.device)
            for b in range(u.shape[0]):
                _launch(div_adjoint_gather_kernel, u, g.shape[1:], [_w(g[b]), _w(code[b]), *ihw], [_w(gu[b])])
        else:  # Warp's generated adjoint (what wp.Tape replays): atomics into a zero-filled buffer
            gu = torch.zeros(u.shape, dtype=u.dtype, device=u.device)
            z = wt(0.0)
            for b in range(u.shape[0]):
                _launch(
                    div_kernel,
                    u,
                    g.shape[1:],
                    [_w(u[b]), _w(code[b]), *ihw],
                    [_w(div[b])],
                    adj_inputs=[_w(gu[b]), None, z, z, z],
                    adj_outputs=[_w(g[b])],
                    adjoint=True,
                )
        return gu, None, None, None


class MassResidual:
    """Bound to one geometry (mask): stencil codes built once by a Warp kernel; then div / energy of any velocity field."""

    def __init__(self, mask, spacing=H, backward="gather"):
        assert backward in ("gather", "auto")
        self.code = stencil_codes(mask)
        self.n_valid = (self.code >= VALID_BIT).flatten(1).sum(1)
        self.ih = tuple(1.0 / float(h) for h in spacing)
        self.backward = backward

    def div(self, u):
        assert u.shape[1] == 3 and tuple(u.shape[2:]) == tuple(self.code.shape[1:]), (
            u.shape,
            self.code.shape,
        )
        return _WarpDiv.apply(u, self.code, self.ih, self.backward)

    def energy(self, u):
        d = self.div(u)
        return (d * d).flatten(1).sum(1) / self.n_valid.to(d.dtype)


# ----------------------------------------------------------------------------------------------- PyTorch / NumPy references
def from_flat(x):
    """cached (7372800, 7) float32 [Ux,Uy,Uz,T,p,wd,mask], flat n = ix + NX*(iy + NY*iz) -> u (3,NX,NY,NZ), mask (NX,NY,NZ)
    (NumPy, contiguous x-major like the UNet output)."""
    g = np.asarray(x).reshape(NZ, NY, NX, 7).transpose(3, 2, 1, 0)  # (7, NX, NY, NZ)
    return np.ascontiguousarray(g[:3]), np.ascontiguousarray(g[6])


def _np_shift(a, axis, step):
    """value at index + step along axis (0 past the edge)."""
    out = np.zeros_like(a)
    n = a.shape[axis]
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    if step > 0:
        src[axis], dst[axis] = slice(1, n), slice(0, n - 1)
    else:
        src[axis], dst[axis] = slice(0, n - 1), slice(1, n)
    out[tuple(dst)] = a[tuple(src)]
    return out


def numpy_derivs(u, valid, h=H):
    """float64 NumPy reference. u (3,NX,NY,NZ), valid bool (NX,NY,NZ) -> J (3 comps, 3 axes, NX,NY,NZ) = D_b u_a with the
    stencil above (0 at invalid voxels), per-axis class masks. div = J[0,0] + J[1,1] + J[2,2]."""
    u = u.astype(np.float64)
    J = np.zeros((3, 3) + valid.shape)
    cls = {}
    for b in range(3):
        vp, vm = _np_shift(valid, b, 1), _np_shift(valid, b, -1)
        cen, fwd, bwd = valid & vp & vm, valid & vp & ~vm, valid & ~vp & vm
        cls[b] = dict(central=cen, onesided=fwd | bwd, flagged=valid & ~vp & ~vm)
        for a in range(3):
            up, um = _np_shift(u[a], b, 1), _np_shift(u[a], b, -1)
            d = np.zeros(valid.shape)
            d[cen] = (up - um)[cen] / (2 * h[b])
            d[fwd] = (up - u[a])[fwd] / h[b]
            d[bwd] = (u[a] - um)[bwd] / h[b]
            J[a, b] = d
    return J, cls


def _t_shift(x, dim, step):
    n = x.shape[dim]
    z = torch.zeros_like(x.narrow(dim, 0, 1))
    if step > 0:
        return torch.cat([x.narrow(dim, 1, n - 1), z], dim)
    return torch.cat([z, x.narrow(dim, 0, n - 1)], dim)


def torch_reference_div(u, valid, h=H):
    """PyTorch reference (independent of the stencil codes): torch.where over boolean neighbour masks.
    u (B,3,NX,NY,NZ), valid bool (B,NX,NY,NZ) -> div (B,NX,NY,NZ). Differentiable by autograd."""
    div = torch.zeros_like(u[:, 0])
    for a in range(3):
        d = a + 1
        ua = u[:, a]
        up, um = _t_shift(ua, d, 1), _t_shift(ua, d, -1)
        vp, vm = _t_shift(valid, d, 1), _t_shift(valid, d, -1)
        cen, fwd, bwd = valid & vp & vm, valid & vp & ~vm, valid & ~vp & vm
        zero = torch.zeros_like(ua)
        div = div + torch.where(
            cen,
            (up - um) / (2 * h[a]),
            torch.where(fwd, (up - ua) / h[a], torch.where(bwd, (ua - um) / h[a], zero)),
        )
    return div


def coeff_fields(mask, dtype=torch.float32):
    """(B,6,NX,NY,NZ) weights of the forward and backward differences [f_x, b_x, f_y, b_y, f_z, b_z]:
    central 0.5/0.5, forward-only 1/0, backward-only 0/1, flagged or invalid 0/0. div = sum_k W_k * diff_k."""
    valid = _batched_mask(mask) > 0.5
    ws = []
    for a in range(3):
        d = a + 1
        vp, vm = _t_shift(valid, d, 1), _t_shift(valid, d, -1)
        cen, fwd, bwd = valid & vp & vm, valid & vp & ~vm, valid & ~vp & vm
        ws += [0.5 * cen + 1.0 * fwd, 0.5 * cen + 1.0 * bwd]
    return torch.stack(ws, 1).to(dtype).contiguous()


def conv_weight(ih, dtype=torch.float32, device="cuda"):
    """(6,1,3,3,3) for F.conv3d(u, w, padding=1, groups=3): channels 2a, 2a+1 = forward, backward difference of u_a along a."""
    w = torch.zeros(6, 1, 3, 3, 3, dtype=dtype)
    for a in range(3):
        c = [1, 1, 1]
        p = list(c)
        p[a] = 2
        m = list(c)
        m[a] = 0
        w[2 * a, 0][tuple(p)] = ih[a]
        w[2 * a, 0][tuple(c)] = -ih[a]
        w[2 * a + 1, 0][tuple(c)] = ih[a]
        w[2 * a + 1, 0][tuple(m)] = -ih[a]
    return w.to(device)


def conv_div(u, W, weight):
    """PyTorch conv3d implementation: one grouped 3x3x3 conv gives the 6 one-sided differences, W selects/blends them."""
    return (F.conv3d(u, weight, padding=1, groups=3) * W).sum(1)


def shift_div(u, W, ih):
    """PyTorch slicing implementation of the same stencil (zero-padded shifted views)."""
    p = F.pad(u, (1, 1, 1, 1, 1, 1))
    c = p[:, :, 1:-1, 1:-1, 1:-1]
    fx = (p[:, 0, 2:, 1:-1, 1:-1] - c[:, 0]) * ih[0]
    bx = (c[:, 0] - p[:, 0, :-2, 1:-1, 1:-1]) * ih[0]
    fy = (p[:, 1, 1:-1, 2:, 1:-1] - c[:, 1]) * ih[1]
    by = (c[:, 1] - p[:, 1, 1:-1, :-2, 1:-1]) * ih[1]
    fz = (p[:, 2, 1:-1, 1:-1, 2:] - c[:, 2]) * ih[2]
    bz = (c[:, 2] - p[:, 2, 1:-1, 1:-1, :-2]) * ih[2]
    return W[:, 0] * fx + W[:, 1] * bx + W[:, 2] * fy + W[:, 3] * by + W[:, 4] * fz + W[:, 5] * bz


def energy_from_div(div, n_valid):
    return (div * div).flatten(1).sum(1) / n_valid.to(div.dtype)


# ----------------------------------------------------------------------------------------------- CLI
ROOT = os.environ.get("WR_ROOT", "/content/dcgpu/warp")
DATA = os.environ.get("WR_DATA", "/content/dcgpu/data/train")
CASES = ["internal_0", "internal_1", "internal_10", "internal_100"]


def load_case(name):
    return from_flat(np.load(f"{DATA}/{name}.npy"))


def cmd_numpy_ref():
    """CPU only: float64 NumPy div per case (saved for the GPU test) and the truth's own residual (the floor)."""
    os.makedirs(f"{ROOT}/ref", exist_ok=True)
    rows = []
    for name in CASES:
        t = time.time()
        u, m = load_case(name)
        valid = m > 0.5
        J, cls = numpy_derivs(u, valid)
        div = J[0, 0] + J[1, 1] + J[2, 2]
        np.save(f"{ROOT}/ref/{name}_div64.npy", div)
        dv = div[valid]
        g2 = (J**2).sum((0, 1))[valid]
        nv = int(valid.sum())
        flagged = cls[0]["flagged"] | cls[1]["flagged"] | cls[2]["flagged"]
        onesided = cls[0]["onesided"] | cls[1]["onesided"] | cls[2]["onesided"]
        interior = valid & ~flagged & ~onesided
        e_norm = float((dv**2).mean())
        rows.append(
            dict(
                case=name,
                n_valid=nv,
                valid_fraction=nv / valid.size,
                E_norm=e_norm,
                E_phys=e_norm * U_STD**2,
                rms_div_norm=float(np.sqrt(e_norm)),
                rms_div_phys=float(np.sqrt(e_norm)) * U_STD,
                rms_gradu_norm=float(np.sqrt(g2.mean())),
                rms_gradu_phys=float(np.sqrt(g2.mean())) * U_STD,
                rel_floor=float(np.sqrt(e_norm) / np.sqrt(g2.mean())),
                flagged_any=int(flagged.sum()),
                flagged_fraction=float(flagged.sum() / nv),
                flagged_per_axis=[int(cls[a]["flagged"].sum()) for a in range(3)],
                onesided_any=int(onesided.sum()),
                onesided_fraction=float(onesided.sum() / nv),
                interior_fraction=float(interior.sum() / nv),
                share_of_sum_div2_from_onesided_or_flagged=float(
                    (div[valid & ~interior] ** 2).sum() / (dv**2).sum()
                ),
                rel_floor_interior_only=float(
                    np.sqrt((div[interior] ** 2).mean() / (J**2).sum((0, 1))[interior].mean())
                ),
                max_abs_div_norm=float(np.abs(dv).max()),
                sec=round(time.time() - t, 1),
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    json.dump(
        dict(definition=__doc__.split("Layout:")[0].strip(), u_std=U_STD, spacing=H, rows=rows),
        open(f"{ROOT}/floor_numpy.json", "w"),
        indent=1,
    )


def _sync():
    torch.cuda.synchronize()


def _maxdiff(a, b):
    a, b = a.double(), b.double()
    d = (a - b).abs()
    scale = b.abs().max().clamp_min(1e-300)
    return dict(max_abs=float(d.max()), max_abs_over_max_ref=float(d.max() / scale), ref_max_abs=float(scale))


def gradcheck_small(dev, out):
    """torch.autograd.gradcheck in float64 on a 12x10x8 grid with a random mask (all stencil classes present)."""
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(2, 12, 10, 8, generator=g) < 0.7).to(dev)
    h = (0.3, 0.2, 0.25)
    rows = {"grid": [2, 12, 10, 8], "mask_density": 0.7, "spacing": h}
    for mode in ("gather", "auto"):
        res = MassResidual(mask, spacing=h, backward=mode)
        if mode == "gather":
            rows["stencil_classes"] = code_stats(res.code)
        u = torch.randn(2, 3, 12, 10, 8, dtype=torch.float64, generator=g).to(dev).requires_grad_(True)
        # nondet_tol: the "auto" adjoint sums with atomics, so two backward passes may differ in the last bits
        kw = dict(eps=1e-6, atol=1e-7, rtol=1e-6, nondet_tol=1e-12)
        ok_div = torch.autograd.gradcheck(lambda x: res.div(x), (u,), **kw)
        ok_e = torch.autograd.gradcheck(lambda x: res.energy(x), (u,), **kw)
        ref = torch_reference_div(u, mask, h)
        fwd = _maxdiff(res.div(u), ref)
        rows[mode] = dict(
            gradcheck_div=bool(ok_div), gradcheck_energy=bool(ok_e), fwd_vs_torch_ref_float64=fwd
        )
        # fp32 Warp vs float64 reference on the same small grid
        u32 = u.detach().float().requires_grad_(True)
        res.energy(u32).sum().backward()
        ur = u.detach().clone().requires_grad_(True)
        energy_from_div(torch_reference_div(ur, mask, h), res.n_valid).sum().backward()
        rows[mode]["fp32_grad_vs_float64"] = _maxdiff(u32.grad, ur.grad)
    out["gradcheck_small"] = rows
    print("gradcheck", json.dumps(rows), flush=True)


def tests(dev, out):
    gradcheck_small(dev, out)
    out["real"] = []
    ih = tuple(1.0 / h for h in H)
    wconv = conv_weight(ih, device=dev)
    for name in CASES:
        u_np, m_np = load_case(name)
        ref_div = torch.from_numpy(np.load(f"{ROOT}/ref/{name}_div64.npy")).to(dev)[None]
        u = torch.from_numpy(u_np).to(dev)[None]
        mask = torch.from_numpy(m_np).to(dev)[None]
        valid = mask > 0.5
        r = {"case": name}
        t0 = time.time()
        res = MassResidual(mask)
        _sync()
        r["stencil"] = code_stats(res.code)[0]
        n_valid = res.n_valid
        e_ref = float((ref_div[valid] ** 2).mean())
        W = coeff_fields(mask)
        divs = {
            "warp": res.div(u),
            "torch_conv3d": conv_div(u, W, wconv),
            "torch_slicing": shift_div(u, W, ih),
            "torch_reference_fp32": torch_reference_div(u, valid),
        }
        r["E_numpy_float64"] = e_ref
        for k, d in divs.items():
            r[f"fwd_{k}_vs_numpy"] = _maxdiff(d, ref_div)
            r[f"fwd_{k}_vs_numpy"]["E"] = float(energy_from_div(d, n_valid)[0])
            r[f"fwd_{k}_vs_numpy"]["E_rel_diff"] = abs(r[f"fwd_{k}_vs_numpy"]["E"] / e_ref - 1)
        r["fwd_warp_invalid_voxels_all_zero"] = bool((divs["warp"][~valid] == 0).all())
        # gradients of E vs PyTorch autograd of the float64 reference
        u64 = u.double().requires_grad_(True)
        energy_from_div(torch_reference_div(u64, valid), n_valid).sum().backward()
        gref = u64.grad
        paths = {
            "warp_gather": lambda x: res.energy(x),
            "torch_conv3d": lambda x: energy_from_div(conv_div(x, W, wconv), n_valid),
            "torch_slicing": lambda x: energy_from_div(shift_div(x, W, ih), n_valid),
        }
        res_auto = MassResidual(mask, backward="auto")
        paths["warp_auto"] = lambda x: res_auto.energy(x)
        for k, f in paths.items():
            x = u.clone().requires_grad_(True)
            f(x).sum().backward()
            r[f"grad_{k}_vs_torch_float64"] = _maxdiff(x.grad, gref)
            r[f"grad_{k}_vs_torch_float64"]["grad_at_invalid_all_zero"] = bool(
                (x.grad[:, :, ~valid[0]] == 0).all()
            )
        x64 = u.double().requires_grad_(True)
        res.energy(x64).sum().backward()
        r["grad_warp_gather_float64_vs_torch_float64"] = _maxdiff(x64.grad, gref)
        del u64, gref, x64, divs
        r["sec"] = round(time.time() - t0, 1)
        out["real"].append(r)
        print("test", name, json.dumps({k: v for k, v in r.items() if k != "stencil"})[:600], flush=True)
        torch.cuda.empty_cache()
    # UNet layout: (B, 5, NX, NY, NZ) output, velocity = pred[:, :3] (a strided view, no copy), batch of 2 cases
    us, ms = zip(*[load_case(n) for n in CASES[:2]])
    pred = torch.randn(2, 5, NX, NY, NZ, device=dev)
    pred[:, :3] = torch.from_numpy(np.stack(us)).to(dev)
    pred.requires_grad_(True)
    mask = torch.from_numpy(np.stack(ms)).to(dev)[:, None]  # split_io's (B,1,NX,NY,NZ)
    res = MassResidual(mask)
    view = pred[:, :3]
    E = res.energy(view)
    E.mean().backward()
    ok = []
    for b in range(2):
        rb = MassResidual(mask[b])
        ub = pred.detach()[b : b + 1, :3].contiguous().requires_grad_(True)
        eb = rb.energy(ub)
        (eb / 2).sum().backward()
        ok.append(
            dict(
                E_rel_diff=float((E[b] / eb[0] - 1).abs()),
                grad_max_abs_diff=float((pred.grad[b : b + 1, :3] - ub.grad).abs().max()),
                grad_T_p_channels_zero=bool((pred.grad[b, 3:] == 0).all()),
            )
        )
    out["unet_layout_strided_batch2"] = dict(view_is_contiguous=bool(view.is_contiguous()), per_sample=ok)
    print("unet layout", json.dumps(out["unet_layout_strided_batch2"]), flush=True)
    # optimization sanity: Adam on the truth velocity itself lowers E (the gradient is usable for test-time optimization)
    u = torch.from_numpy(us[0]).to(dev)[None].clone().requires_grad_(True)
    res = MassResidual(torch.from_numpy(ms[0]).to(dev))
    u_init = u.detach().clone()
    opt = torch.optim.Adam([u], lr=1e-3)
    e0 = float(res.energy(u))
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        res.energy(u).sum().backward()
        opt.step()
    valid = torch.from_numpy(ms[0]).to(dev)[None, None].expand_as(u) > 0.5
    out["adam_100_steps_on_truth"] = dict(
        E_before=e0,
        E_after=float(res.energy(u)),
        lr=1e-3,
        rel_change_u_valid=float((u.detach() - u_init)[valid].norm() / u_init[valid].norm()),
    )
    print("adam", json.dumps(out["adam_100_steps_on_truth"]), flush=True)


def _time(fn, u, backward, warmup=5, reps=30):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for r in range(warmup + reps):
        u.grad = None
        _sync()
        if r == warmup:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        s.record()
        E = fn(u).mean()
        if backward:
            E.backward()
        e.record()
        _sync()
        if r >= warmup:
            ts.append(s.elapsed_time(e))
        del E
    peak = torch.cuda.max_memory_allocated() - base
    u.grad = None
    ts = np.array(ts)
    return dict(
        ms_median=float(np.median(ts)),
        ms_p10=float(np.percentile(ts, 10)),
        ms_p90=float(np.percentile(ts, 90)),
        reps=reps,
        warmup=warmup,
        peak_extra_mb=peak / 2**20,
    )


def _kernel_only(dev, u, code, reps=50):
    """Back-to-back launches of the Warp kernels alone (arrays wrapped once): GPU time without Python/autograd overhead."""
    ih = [wp.float32(1.0 / h) for h in H]
    div = torch.empty(u.shape[2:], device=dev)
    g = torch.randn(u.shape[2:], device=dev)
    gu = torch.zeros(u.shape[1:], device=dev)
    a_u, a_c, a_d, a_g, a_gu = (_w(t) for t in (u[0], code[0], div, g, gu))
    st = _stream(u)
    jobs = {
        "div_forward": lambda: wp.launch(
            div_kernel, dim=div.shape, inputs=[a_u, a_c, *ih], outputs=[a_d], stream=st
        ),
        "adjoint_gather": lambda: wp.launch(
            div_adjoint_gather_kernel, dim=div.shape, inputs=[a_g, a_c, *ih], outputs=[a_gu], stream=st
        ),
        "adjoint_auto_no_zero_fill": lambda: wp.launch(
            div_kernel,
            dim=div.shape,
            inputs=[a_u, a_c, *ih],
            outputs=[a_d],
            adj_inputs=[a_gu, None, ih[0], ih[0], ih[0]],
            adj_outputs=[a_g],
            adjoint=True,
            stream=st,
        ),
    }
    out = {}
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for k, f in jobs.items():
        for _ in range(5):
            f()
        _sync()
        s.record()
        for _ in range(reps):
            f()
        e.record()
        _sync()
        ms = s.elapsed_time(e) / reps
        n = div.numel()
        # compulsory DRAM bytes per voxel: forward u 12 + code 1 + div 4; gather g 4 + code 1 + gu 12
        out[k] = dict(ms=ms, GBps_compulsory_17B_per_voxel=17 * n / (ms * 1e-3) / 1e9)
    return out


def bench(dev, out):
    ih = tuple(1.0 / h for h in H)
    wconv = conv_weight(ih, device=dev)
    rows = []
    for B in (1, 2):
        us, ms = zip(*[load_case(n) for n in CASES[:B]])
        u = torch.from_numpy(np.stack(us)).to(dev).requires_grad_(True)
        mask = torch.from_numpy(np.stack(ms)).to(dev)
        t = time.time()
        res = MassResidual(mask)
        _sync()
        res_auto = MassResidual(mask, backward="auto")
        W = coeff_fields(mask)
        nv = res.n_valid
        paths = {
            "warp_gather": lambda x: res.energy(x),
            "warp_auto": lambda x: res_auto.energy(x),
            "torch_conv3d": lambda x: energy_from_div(conv_div(x, W, wconv), nv),
            "torch_slicing": lambda x: energy_from_div(shift_div(x, W, ih), nv),
        }
        try:
            comp = torch.compile(lambda x: energy_from_div(shift_div(x, W, ih), nv))
            comp(u).sum().backward()
            u.grad = None
            paths["torch_slicing_compiled"] = comp
        except Exception as ex:  # noqa: BLE001
            out.setdefault("compile_error", repr(ex)[:400])
        for k, f in paths.items():
            for bwd in (False, True):
                r = dict(path=k, batch=B, pass_="fwd+bwd" if bwd else "fwd", dtype="fp32")
                r.update(_time(f, u, bwd))
                rows.append(r)
                print("bench", json.dumps(r), flush=True)
        # geometry setup cost (once per case): Warp stencil codes vs torch coefficient fields
        for k, f in (
            ("warp_stencil_codes", lambda: stencil_codes(mask)),
            ("torch_coeff_fields", lambda: coeff_fields(mask)),
        ):
            f()
            _sync()
            t = time.time()
            for _ in range(10):
                f()
            _sync()
            rows.append(
                dict(
                    path=k,
                    batch=B,
                    pass_="setup_once_per_geometry",
                    dtype="-",
                    ms_median=(time.time() - t) * 100,
                )
            )
        if B == 1:
            out["warp_kernel_only_batch1"] = _kernel_only(dev, u.detach(), res.code)
            print("kernel only", json.dumps(out["warp_kernel_only_batch1"]), flush=True)
        del u, paths
        W = res = res_auto = None
        torch.cuda.empty_cache()
    out["bench"] = rows


def cmd_gpu():
    dev = torch.device("cuda")
    wp.init()
    out = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        warp=wp.__version__,
        started=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        grid=[NX, NY, NZ],
        spacing=H,
    )
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    if what in ("all", "test"):
        tests(dev, out)
        json.dump(out, open(f"{ROOT}/tests.json", "w"), indent=1)
    if what in ("all", "bench"):
        out = dict(out)
        bench(dev, out)
        json.dump(out, open(f"{ROOT}/bench.json", "w"), indent=1)


def cmd_table():
    """Build table.md from the raw JSON (floor_numpy.json, tests.json, bench.json in the given directory)."""
    d = sys.argv[2]
    fl = json.load(open(f"{d}/floor_numpy.json"))
    te = json.load(open(f"{d}/tests.json"))
    be = json.load(open(f"{d}/bench.json"))
    L = [
        f"# Warp mass-conservation residual: measured ({be['gpu']}, torch {be['torch']}, warp {be['warp']})",
        "",
        "All numbers re-read from bench.json / tests.json / floor_numpy.json (this table is generated by "
        "`warp_residual.py table`). fp32, full 960x96x80 grid, real TRAIN cases. E per sample = mean over valid voxels "
        "of div^2; timed op = E.mean() (fwd) and E.mean().backward() (fwd+bwd); CUDA events, median over reps after "
        "warmup; peak = max_memory_allocated above the inputs (u, mask-derived tables).",
        "",
        "## Speed and memory",
        "",
        "| path | batch | pass | ms median (p10-p90) | peak extra MB |",
        "|---|---|---|---|---|",
    ]
    for r in be["bench"]:
        if r["pass_"] == "setup_once_per_geometry":
            continue
        L.append(
            f"| {r['path']} | {r['batch']} | {r['pass_']} | {r['ms_median']:.3f} ({r['ms_p10']:.3f}-{r['ms_p90']:.3f}) "
            f"| {r['peak_extra_mb']:.0f} |"
        )
    L += [
        "",
        "Speed-up of warp_gather over each PyTorch path (median ms ratio):",
        "",
        "| vs | batch | fwd | fwd+bwd |",
        "|---|---|---|---|",
    ]
    get = {(r["path"], r["batch"], r["pass_"]): r for r in be["bench"]}
    for p in ("torch_conv3d", "torch_slicing", "torch_slicing_compiled", "warp_auto"):
        for B in (1, 2):
            if (p, B, "fwd") in get:
                L.append(
                    f"| {p} | {B} | {get[(p, B, 'fwd')]['ms_median'] / get[('warp_gather', B, 'fwd')]['ms_median']:.2f}x "
                    f"| {get[(p, B, 'fwd+bwd')]['ms_median'] / get[('warp_gather', B, 'fwd+bwd')]['ms_median']:.2f}x |"
                )
    L += [
        "",
        "Setup once per geometry (ms): "
        + ", ".join(
            f"{r['path']} B={r['batch']} {r['ms_median']:.2f}"
            for r in be["bench"]
            if r["pass_"] == "setup_once_per_geometry"
        ),
    ]
    ko = be.get("warp_kernel_only_batch1", {})
    if ko:
        L += [
            "",
            "Warp kernels alone, batch 1, back-to-back launches (no Python/autograd): "
            + "; ".join(
                f"{k} {v['ms']:.3f} ms ({v['GBps_compulsory_17B_per_voxel']:.0f} GB/s of compulsory traffic)"
                for k, v in ko.items()
            ),
        ]
    if "compile_error" in be:
        L += ["", f"torch.compile failed: {be['compile_error']}"]
    L += [
        "",
        "## Correctness (fp32 vs float64 references, real data)",
        "",
        "| case | E float64 | Warp E rel diff | Warp div max abs diff (max/max_ref) | conv3d div max abs | slicing div max abs "
        "| grad Warp gather max abs / max ref | grad Warp auto | grad conv3d | grad slicing | float64 Warp grad |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in te["real"]:
        f = r["fwd_warp_vs_numpy"]
        L.append(
            f"| {r['case']} | {r['E_numpy_float64']:.6g} | {f['E_rel_diff']:.1e} | {f['max_abs']:.2e} "
            f"({f['max_abs_over_max_ref']:.1e}) | {r['fwd_torch_conv3d_vs_numpy']['max_abs']:.2e} "
            f"| {r['fwd_torch_slicing_vs_numpy']['max_abs']:.2e} | "
            + " | ".join(
                f"{r[f'grad_{k}_vs_torch_float64']['max_abs_over_max_ref']:.1e}"
                for k in ("warp_gather", "warp_auto", "torch_conv3d", "torch_slicing")
            )
            + f" | {r['grad_warp_gather_float64_vs_torch_float64']['max_abs_over_max_ref']:.1e} |"
        )
    gc = te["gradcheck_small"]
    L += [
        "",
        "gradcheck float64, 2x12x10x8 random mask (density 0.7): "
        + "; ".join(
            f"{m}: div {gc[m]['gradcheck_div']}, energy {gc[m]['gradcheck_energy']}, fwd max abs vs torch float64 "
            f"{gc[m]['fwd_vs_torch_ref_float64']['max_abs']:.1e}"
            for m in ("gather", "auto")
        )
        + ". Stencil classes in that "
        "grid (sample 0): "
        + json.dumps(
            {k: v for k, v in gc["stencil_classes"][0].items() if k.startswith(("cent", "ones", "flag"))}
        ),
        "",
        "UNet layout (B=2, velocity = pred[:, :3] strided view of a (2,5,960,96,80) tensor): "
        + json.dumps(te["unet_layout_strided_batch2"]),
        "",
        "Adam on the CFD truth's velocity, 100 steps, lr 1e-3: " + json.dumps(te["adam_100_steps_on_truth"]),
    ]
    L += [
        "",
        "## Floor: the CFD truth's own residual (NumPy float64)",
        "",
        "| case | valid voxels | E (normalized) | E (1/s^2) | RMS div (1/s) | RMS grad u (1/s) | RMS div / RMS grad u "
        "| same, interior voxels only | flagged voxels (fraction) | one-sided voxels (fraction) | share of sum div^2 from one-sided/flagged |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in fl["rows"]:
        L.append(
            f"| {r['case']} | {r['n_valid']} | {r['E_norm']:.4g} | {r['E_phys']:.4g} | {r['rms_div_phys']:.4g} "
            f"| {r['rms_gradu_phys']:.4g} | {r['rel_floor']:.4f} | {r['rel_floor_interior_only']:.4f} | {r['flagged_any']} "
            f"({r['flagged_fraction']:.2e}) | {r['onesided_any']} ({r['onesided_fraction']:.3f}) "
            f"| {r['share_of_sum_div2_from_onesided_or_flagged']:.3f} |"
        )
    open(f"{d}/table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"numpy_ref": cmd_numpy_ref, "gpu": cmd_gpu, "table": cmd_table}[sys.argv[1]]()
