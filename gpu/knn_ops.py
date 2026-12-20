"""k-nearest-neighbour search, three ways behind one interface:  knn(points, queries, k, impl) -> (idx, dist)

    points (N, 3), queries (M, 3)  ->  idx (M, k) int64 into points, dist (M, k) float32, ascending.
    Same contract as PhysicsNeMo's physicsnemo.nn.functional.knn (f894513), which AeroJEPA's decoder,
    predictor and local attention call with idx only (distances are discarded; coordinates carry no gradient),
    so no backward pass is needed: the indices are integers and the coordinates are fixed data.

impl:
  physicsnemo  PhysicsNeMo's dispatcher. On CUDA it prefers cuML; without cuML (this box, and box 1) it falls
               back to its torch version: an (N, M, 3) difference tensor, a norm, topk over N.
  torch        plain PyTorch, chunked: torch.cdist + topk per block of queries (bounded memory).
  warp         NVIDIA Warp kernel: one thread per query scans all points, best-k list in a local vector.
  cuda         CUDA C++ extension (csrc/knn.cu): one thread per query, points tiled through shared memory,
               best-k in registers, the point list split across block rows when queries are few.

install(knn="cuda") swaps the kNN used inside PhysicsNeMo's AeroJEPA modules (decoder, predictor, local
attention) for one of these; pnm/model.py calls it when model.knn_impl is set (off by default).
"""
from __future__ import annotations

import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ext = None
_SIZES = (8, 16, 32, 64)


def _cuda_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        _ext = load(name="pnm_knn_cuda", sources=[os.path.join(_HERE, "csrc", "knn.cu")],
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"], verbose=False)
    return _ext


def _check(points, queries, k):
    if points.ndim != 2 or queries.ndim != 2 or points.shape[1] != queries.shape[1]:
        raise ValueError(f"points {tuple(points.shape)} and queries {tuple(queries.shape)} must be (N, D), (M, D)")
    if k > points.shape[0]:
        raise ValueError(f"k = {k} > number of points {points.shape[0]}")


def knn_physicsnemo(points, queries, k):
    from physicsnemo.nn.functional.neighbors.knn.knn import KNN
    return KNN.dispatch(points, queries, k)


def knn_torch(points, queries, k, chunk=8192):
    """Plain PyTorch: cdist + topk per block of queries; memory O(chunk * N)."""
    _check(points, queries, k)
    out_i, out_d = [], []
    for a in range(0, queries.shape[0], chunk):
        d = torch.cdist(queries[a:a + chunk].float(), points.float(), compute_mode="donot_use_mm_for_euclid_dist")
        dist, idx = d.topk(k, dim=1, largest=False, sorted=True)
        out_i.append(idx)
        out_d.append(dist)
    if not out_i:
        return queries.new_zeros((0, k), dtype=torch.long), queries.new_zeros((0, k), dtype=torch.float32)
    return torch.cat(out_i), torch.cat(out_d)


def _splits(n_pts, n_qry, sms):
    """Cut the point list so the grid has about 4 blocks per SM, each slice at least 1,024 points."""
    q_blocks = (n_qry + 127) // 128
    want = max(1, (4 * sms + q_blocks - 1) // q_blocks)
    return int(max(1, min(want, n_pts // 1024)))


def _merge(idx, d2, k):
    """(S, M, K) partial lists from S slices -> (M, k) final, ascending; one small topk over S*K candidates."""
    S, M, K = idx.shape
    if S == 1:
        return idx[0, :, :k], d2[0, :, :k].sqrt()
    d2 = d2.permute(1, 0, 2).reshape(M, S * K)
    idx = idx.permute(1, 0, 2).reshape(M, S * K)
    best, pos = d2.topk(k, dim=1, largest=False, sorted=True)
    return idx.gather(1, pos), best.sqrt()


def knn_cuda(points, queries, k, splits=None):
    _check(points, queries, k)
    K = next((s for s in _SIZES if s >= k), None)
    if K is None:
        raise ValueError("k <= 64 supported")
    if queries.shape[0] == 0:
        return queries.new_zeros((0, k), dtype=torch.long), queries.new_zeros((0, k), dtype=torch.float32)
    if splits is None:
        splits = _splits(points.shape[0], queries.shape[0], torch.cuda.get_device_properties(queries.device).multi_processor_count)
    idx, d2 = _cuda_ext().knn_partial(points.float(), queries.float(), K, splits)
    i, d = _merge(idx, d2, k)
    return i.contiguous(), d.contiguous()


_warp_kernels = {}


def _warp_kernel(K):
    if K not in _warp_kernels:
        import warp as wp
        wp.init()
        vec_k = wp.types.vector(length=K, dtype=wp.float32)
        ivec_k = wp.types.vector(length=K, dtype=wp.int32)

        @wp.kernel(module="unique")
        def knn_warp(pts: wp.array(dtype=wp.vec3), qry: wp.array(dtype=wp.vec3),
                     out_i: wp.array2d(dtype=wp.int32), out_d: wp.array2d(dtype=wp.float32)):
            q = wp.tid()                                 # one thread per query
            x = qry[q]
            bd = vec_k()                                 # best-K squared distances, ascending
            bi = ivec_k()
            for s in range(K):
                bd[s] = 1.0e30
                bi[s] = -1
            for j in range(pts.shape[0]):                # scan every point
                d = wp.length_sq(pts[j] - x)
                if d < bd[K - 1]:
                    i = j
                    for s in range(K):                   # swap-insert, as in csrc/knn.cu
                        if d < bd[s]:
                            td = bd[s]
                            bd[s] = d
                            d = td
                            ti = bi[s]
                            bi[s] = i
                            i = ti
            for s in range(K):
                out_i[q, s] = bi[s]
                out_d[q, s] = wp.sqrt(bd[s])

        _warp_kernels[K] = knn_warp
    return _warp_kernels[K]


def knn_warp(points, queries, k):
    import warp as wp
    _check(points, queries, k)
    M = queries.shape[0]
    if M == 0:
        return queries.new_zeros((0, k), dtype=torch.long), queries.new_zeros((0, k), dtype=torch.float32)
    K = next((s for s in _SIZES if s >= k), None)
    kern = _warp_kernel(K)
    p, q = points.float().contiguous(), queries.float().contiguous()
    oi = torch.empty((M, K), dtype=torch.int32, device=q.device)
    od = torch.empty((M, K), dtype=torch.float32, device=q.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(q.device))
    wp.launch(kern, dim=M, inputs=[wp.from_torch(p, dtype=wp.vec3), wp.from_torch(q, dtype=wp.vec3)],
              outputs=[wp.from_torch(oi), wp.from_torch(od)], stream=stream)
    return oi[:, :k].long(), od[:, :k].contiguous()


IMPLS = {"physicsnemo": knn_physicsnemo, "torch": knn_torch, "warp": knn_warp, "cuda": knn_cuda}


def knn(points, queries, k, impl="cuda"):
    return IMPLS[impl](points, queries, k)


def _spec_fn(impl):
    f = IMPLS[impl]

    def knn_spec(points, queries, k, implementation=None):   # PhysicsNeMo's knn signature
        if not points.is_cuda:
            return knn_physicsnemo(points, queries, k)       # CPU tensors: unchanged PhysicsNeMo path
        return f(points, queries, k)
    knn_spec.impl = impl
    return knn_spec


_ORIG = {}


def install(knn="cuda", sigreg="torch"):
    """Use `knn` inside PhysicsNeMo's AeroJEPA modules ('physicsnemo' restores the original)."""
    import physicsnemo.experimental.models.aerojepa.decoder as dec
    import physicsnemo.experimental.models.aerojepa.predictor as pred
    import physicsnemo.nn.module.point_transformer_attention as pta
    for m in (dec, pred, pta):
        _ORIG.setdefault(m, m.knn)
        m.knn = _ORIG[m] if knn == "physicsnemo" else _spec_fn(knn)
    assert sigreg == "torch", "only the kNN is replaced"
