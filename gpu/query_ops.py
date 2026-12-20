"""Per-point query path for AeroJEPA (contribution 1: constant cost per query point). Nothing here changes pnm/.

kNN of query points among token centres, same contract as knn_ops.knn: idx (Q, k) int64, dist (Q, k) ascending.
  grid_knn(points, queries, k)   uniform grid (cell list) over the centres, built once per token set
                                 (build_grid); exact ring search in csrc/grid_knn.h. CUDA kernel on GPU tensors,
                                 the same C++ function on CPU tensors (csrc/grid_knn_cpu.cpp).
  knn_warp_grid(points, ...)     Warp HashGrid version (portable comparison): radius query, radius doubled until
                                 k points fall inside it.
  knn_ops.knn(..., "cuda")       brute force, O(tokens) per query (the existing fused kernel).

Decoder (inference only), same math as PhysicsNeMo's QueryTokenDecoder.forward:
  decode_fused(dec, feats, coords, q, q_sdf, cond)   grid kNN once per chunk, K/V projections of the tokens once
                                 per call (PhysicsNeMo redoes them for every query chunk), and csrc/local_attn.cu
                                 around the attention MLPs (no gathered K/V or (n, H, k, hd) temporaries).
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.fx.experimental.symbolic_shapes as _ss

# Same shim as pnm/__init__.py: PhysicsNeMo f894513 imports a torch>=2.13 helper used only by FLARE attention.
if not hasattr(_ss, "has_static_value"):
    _ss.has_static_value = lambda a: isinstance(a, (bool, int, float))

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_SIZES = (8, 16, 32, 64)
_exts = {}


def _load(name, src, cuda):
    if name not in _exts:
        from torch.utils.cpp_extension import load
        kw = dict(extra_cflags=["-O3"], extra_include_paths=[os.path.join(_HERE, "csrc")], verbose=False)
        if cuda:
            kw["extra_cuda_cflags"] = ["-O3", "-lineinfo"]
        _exts[name] = load(name=name, sources=[os.path.join(_HERE, "csrc", src)], **kw)
    return _exts[name]


def _grid_ext(cuda):
    return _load("pnm_grid_knn_cuda", "grid_knn.cu", True) if cuda else _load("pnm_grid_knn_cpu", "grid_knn_cpu.cpp", False)


def _attn_ext():
    return _load("pnm_local_attn_cuda", "local_attn.cu", True)


def _kpad(k):
    K = next((s for s in _SIZES if s >= k), None)
    if K is None:
        raise ValueError(f"k = {k}: k <= 64 supported")
    return K


@dataclass
class Grid:
    pts: torch.Tensor      # (n, 3) float32, sorted by cell
    order: torch.Tensor    # (n,) int32 sorted position -> original index
    start: torch.Tensor    # (ncell + 1,) int32
    lo: tuple              # grid origin (x, y, z)
    h: float               # cell size
    dims: tuple            # cells per axis
    slack: float           # rounding slack on the stopping bound (only ever makes the search longer)
    n: int

    def cell_ids(self, x):
        lo = torch.tensor(self.lo, device=x.device, dtype=torch.float32)
        hi = torch.tensor(self.dims, device=x.device) - 1
        c = torch.minimum(torch.clamp(((x.float() - lo) / self.h).floor(), min=0).long(), hi)
        return (c[:, 2] * self.dims[1] + c[:, 1]) * self.dims[0] + c[:, 0]


def _cell_size(ext, n, per_cell):
    emax = max(ext)
    nd = [e for e in ext if e > 1e-7 * emax]
    if not nd:
        return 1.0, 1
    return (math.prod(nd) * per_cell / n) ** (1.0 / len(nd)), len(nd)


def build_grid(points, per_cell=2.0, cell=None, max_cells_per_point=8):
    """Sort points (N, 3) into a uniform grid. Cell size: about `per_cell` points per occupied cell (a few
    adjustments using the real occupancy, so surfaces and clusters get smaller cells than the bounding box
    suggests), or `cell` if given. Once per token set; it reads a few numbers back to the host."""
    p = points.detach().float().contiguous()
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), got {tuple(p.shape)}")
    n = p.shape[0]
    if n == 0:
        raise ValueError("no points")
    lo_t = p.min(0).values
    lo, hi = lo_t.tolist(), p.max(0).values.tolist()
    ext = [b - a for a, b in zip(lo, hi)]
    cap = max_cells_per_point * n + 64

    def dims_of(h):
        return tuple(min(int(e / h) + 1, 1 << 16) for e in ext)

    def ids(h, dims):
        g = Grid(None, None, None, tuple(lo), h, dims, 0.0, n)
        return g.cell_ids(p)

    if cell is not None:
        h = float(cell)
    elif max(ext) == 0:
        h = 1.0
    else:
        h, d = _cell_size(ext, n, per_cell)
        for _ in range(8):
            dims = dims_of(h)
            if math.prod(dims) > cap:
                h *= (math.prod(dims) / cap) ** (1.0 / d) * 1.01
                continue
            mean = n / torch.unique(ids(h, dims)).numel()
            r = per_cell / mean
            if 0.7 < r < 1.4:
                break
            h_new = h * r ** (1.0 / d)
            if r > 1 and math.prod(dims_of(h_new)) <= 1:
                break
            h = h_new
    dims = dims_of(h)
    if math.prod(dims) > 4 * cap:
        raise ValueError(f"cell size {h} gives {math.prod(dims)} cells; use a larger cell")
    cid = ids(h, dims)
    order = torch.argsort(cid, stable=True)
    counts = torch.bincount(cid, minlength=math.prod(dims))
    start = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()
    scale = max(max(abs(v) for v in lo + hi), h)
    return Grid(p[order].contiguous(), order.int().contiguous(), start.contiguous(), tuple(lo), float(h), dims,
                1e-5 * scale, n)


def grid_knn(points, queries, k, grid=None, sort_queries=False, per_cell=2.0, return_rings=False):
    """Exact kNN with a uniform grid. points (N, 3) or a prebuilt `grid`; queries (Q, 3) on the same device.
    Returns idx (Q, k) int64, dist (Q, k) float32 ascending (+ rings searched per query if return_rings)."""
    if grid is None:
        grid = build_grid(points, per_cell)
    if queries.ndim != 2 or queries.shape[1] != 3:
        raise ValueError(f"queries must be (Q, 3), got {tuple(queries.shape)}")
    if k > grid.n:
        raise ValueError(f"k = {k} > number of points {grid.n}")
    if queries.device != grid.pts.device:
        raise ValueError("queries and grid on different devices")
    K = _kpad(k)
    q = queries.detach().float().contiguous()
    perm = None
    if sort_queries and q.shape[0] > 1:          # neighbouring threads then walk neighbouring cells
        perm = torch.argsort(grid.cell_ids(q))
        q = q[perm]
    i, d2, rings = _grid_ext(q.is_cuda).grid_knn(grid.pts, grid.order, grid.start, q, *grid.lo, grid.h, grid.slack,
                                                 *grid.dims, K, return_rings)
    i, d = i[:, :k], d2[:, :k].sqrt()
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        i, d = i[inv], d[inv]
        rings = rings[inv] if return_rings else rings
    out = (i.contiguous(), d.contiguous())
    return out + (rings,) if return_rings else out


_warp_kernels = {}


def _warp_grid_kernel(K):
    if K not in _warp_kernels:
        import warp as wp
        vec_k = wp.types.vector(length=K, dtype=wp.float32)
        ivec_k = wp.types.vector(length=K, dtype=wp.int32)

        @wp.kernel(module="unique")
        def knn_hashgrid(grid: wp.uint64, pts: wp.array(dtype=wp.vec3), qry: wp.array(dtype=wp.vec3), r0: float,
                         out_i: wp.array2d(dtype=wp.int32), out_d: wp.array2d(dtype=wp.float32)):
            t = wp.tid()
            x = qry[t]
            bd = vec_k()
            bi = ivec_k()
            r = r0
            found = int(0)
            it = int(0)
            while found < K and it < 40:             # all points within r are visited; if k of them are, done
                for s in range(K):
                    bd[s] = 1.0e30
                    bi[s] = -1
                found = int(0)
                r2 = r * r
                query = wp.hash_grid_query(grid, x, r)
                j = int(0)
                while wp.hash_grid_query_next(query, j):
                    d = wp.length_sq(pts[j] - x)
                    if d <= r2:
                        found += 1
                        if d < bd[K - 1]:
                            i = j
                            for s in range(K):
                                if d < bd[s]:
                                    td = bd[s]
                                    bd[s] = d
                                    d = td
                                    ti = bi[s]
                                    bi[s] = i
                                    i = ti
                r = r * 2.0
                it += 1
            for s in range(K):
                out_i[t, s] = bi[s]
                out_d[t, s] = wp.sqrt(bd[s])

        _warp_kernels[K] = knn_hashgrid
    return _warp_kernels[K]


def knn_warp_grid(points, queries, k, grid_dim=128, r0=None):
    """Warp HashGrid kNN (exact): start radius from the density, doubled per thread until k points are inside.
    Limit: a radius wider than grid_dim cells wraps around Warp's hashed cells (far-away queries)."""
    import warp as wp
    if k > points.shape[0]:
        raise ValueError(f"k = {k} > number of points {points.shape[0]}")
    K = _kpad(k)
    M = queries.shape[0]
    if M == 0:
        return queries.new_zeros((0, k), dtype=torch.long), queries.new_zeros((0, k))
    wp.init()
    p, q = points.detach().float().contiguous(), queries.detach().float().contiguous()
    dev = "cpu" if not p.is_cuda else f"cuda:{p.device.index or 0}"
    if r0 is None:
        ext = (p.max(0).values - p.min(0).values).tolist()
        h, _ = _cell_size(ext, p.shape[0], K) if max(ext) > 0 else (1.0, 1)
        r0 = 0.62 * h                                # sphere with the volume of a cube holding ~K points
    grid = wp.HashGrid(grid_dim, grid_dim, grid_dim, device=dev)
    wpts = wp.from_torch(p, dtype=wp.vec3) if p.is_cuda else wp.array(p.numpy(), dtype=wp.vec3, device="cpu")
    wq = wp.from_torch(q, dtype=wp.vec3) if q.is_cuda else wp.array(q.numpy(), dtype=wp.vec3, device="cpu")
    oi = torch.empty((M, K), dtype=torch.int32, device=q.device)
    od = torch.empty((M, K), dtype=torch.float32, device=q.device)
    if p.is_cuda:
        stream = wp.stream_from_torch(torch.cuda.current_stream(q.device))
        with wp.ScopedStream(stream):
            grid.build(points=wpts, radius=float(r0))
            wp.launch(_warp_grid_kernel(K), dim=M, inputs=[grid.id, wpts, wq, float(r0)],
                      outputs=[wp.from_torch(oi), wp.from_torch(od)])
    else:
        grid.build(points=wpts, radius=float(r0))
        woi, wod = wp.zeros((M, K), dtype=wp.int32, device="cpu"), wp.zeros((M, K), dtype=wp.float32, device="cpu")
        wp.launch(_warp_grid_kernel(K), dim=M, inputs=[grid.id, wpts, wq, float(r0)], outputs=[woi, wod], device="cpu")
        oi, od = torch.from_numpy(woi.numpy()), torch.from_numpy(wod.numpy())
    return oi[:, :k].long(), od[:, :k].contiguous()


def knn_query(points, queries, k, impl="grid", grid=None):
    """One entry point: impl grid | warp_grid | brute (knn_ops: CUDA kernel on GPU, chunked cdist on CPU) |
    physicsnemo (PhysicsNeMo's knn in 4,096-query chunks, as its decoder calls it)."""
    if impl == "grid":
        return grid_knn(points, queries, k, grid=grid)
    if impl == "warp_grid":
        return knn_warp_grid(points, queries, k)
    import knn_ops
    if impl == "brute":
        return knn_ops.knn(points, queries, k, "cuda" if queries.is_cuda else "torch")
    if impl == "physicsnemo":
        outs = [knn_ops.knn_physicsnemo(points.float(), queries[a:a + 4096].float(), k)
                for a in range(0, queries.shape[0], 4096)]
        return torch.cat([o[0] for o in outs]).long(), torch.cat([o[1] for o in outs])
    raise ValueError(impl)


# ---------------------------------------------------------------- decoder cross-attention, inference only
def kv_cache(blk, feats):
    """k_proj / v_proj of a LocalTokenCrossAttentionBlock's normalised context: depends only on the tokens."""
    if blk.conditioning is not None:
        raise NotImplementedError("conditioned cross-attention blocks are not supported (the decoder has none)")
    kv = blk.norm_kv(feats)
    return blk.k_proj(kv).float().contiguous(), blk.v_proj(kv).float().contiguous()


def attend_fused(blk, q_in, qc, kc, idx, kt, vt):
    """= blk._attend(q_in, kv_in, qc, kc, idx, None) given kt, vt = kv_cache(blk, context)."""
    n, kk = idx.shape
    H, hd = blk.num_heads, blk.head_dim
    q = blk.q_proj(q_in).float().contiguous()
    rel = kc.index_select(0, idx.reshape(-1)).view(n, kk, -1) - qc[:, None]
    rb = blk.pos_proj(rel).float().contiguous()                         # (n, kk, D): GEMM, kept
    if q.is_cuda:
        ext, idx = _attn_ext(), idx.contiguous()
        attn_in = ext.attn_in(q, kt, idx, rb)                           # gather K fused with q - k + rb
        logits = blk.attn_proj(attn_in).float().contiguous()            # (n, kk, H): GEMM, kept
        out = ext.attn_out(logits, vt, idx, rb)                         # gather V + softmax + weighted sum
    else:                                                               # CPU: the same math in torch
        logits = blk.attn_proj(q[:, None] - kt[idx] + rb)
        w = torch.softmax(logits, dim=1)
        out = (w[..., None] * (vt[idx] + rb).view(n, kk, H, hd)).sum(1).reshape(n, H * hd)
    return blk.dropout(blk.out_proj(out))


def block_fused(blk, x, qc, kc, idx, kt, vt):
    """= blk(x, qc, context, kc, precomputed_idx=idx) for an unconditioned block without batch masks."""
    k = min(blk.neighbor_k, kc.shape[0])
    out = x + attend_fused(blk, blk.norm_q(x), qc, kc, idx[:, :k], kt, vt)
    return blk.ffn(out, cond=None)


def decode_fused(dec, feats, coords, q, q_sdf=None, cond=None, chunk=None, knn="grid", grid=None):
    """= dec.forward(query_pos=q, query_sdf=q_sdf, target_tokens=TokenSet(feats, coords), cond=cond)[0] for one
    token set (M, D) / (M, 3), inference only. knn: grid | brute | physicsnemo | warp_grid."""
    if torch.is_grad_enabled():
        raise RuntimeError("decode_fused is inference only: call it under torch.no_grad() (training uses dec.forward)")
    chunk = chunk or dec.query_chunk_size
    k = min(int(dec.cross_blocks[0].neighbor_k), coords.shape[0])
    caches = [kv_cache(b, feats) for b in dec.cross_blocks]
    if knn == "grid" and grid is None:
        grid = build_grid(coords)
    preds = []
    for a in range(0, q.shape[0], chunk):
        qp = q[a:a + chunk]
        sd = None if q_sdf is None else q_sdf[a:a + chunk]
        x = dec.query_in(dec._build_query_inputs(query_pos=qp, query_sdf=sd, cond=None if cond is None else cond[a:a + chunk]))
        idx = knn_query(coords, qp, k, knn, grid=grid)[0]
        for blk, (kt, vt) in zip(dec.cross_blocks, caches):
            x = block_fused(blk, x, qp, coords, idx, kt, vt)
        hid = dec.trunk(x)
        if dec.final_refinement is not None:
            hid = hid + dec.final_refinement(hid)
        preds.append(dec._apply_wall_gate(dec._apply_head(hid), sd))
    return torch.cat(preds, 0) if preds else q.new_zeros((0, dec.out.out_features if dec.out is not None else 4))
