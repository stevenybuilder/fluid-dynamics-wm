"""Correctness of gpu/knn_ops.py against an exact float64 reference.  python -m pytest gpu/test_knn.py -q

Tolerance: distances |d - d_ref| <= 1e-5 * max(1, d_ref) (float32 arithmetic);
indices identical wherever the reference has no near-tie (relative gap > 1e-5 * max(1, d) between consecutive
sorted distances, up to the (k+1)-th); with near-ties float32 cannot order them, so only distances are compared.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PNM_ROOT", os.path.join(os.path.dirname(__file__), "..", "models", "wakes")))
import pnm  # noqa: F401,E402
import knn_ops  # noqa: E402

IMPLS = ("cuda", "warp")
dev = "cuda"


def ref_knn(p, q, k, chunk=256):
    """Exact: float64 distances, full sort."""
    out_i, out_d, gap_ok = [], [], []
    p64 = p.double()
    for a in range(0, q.shape[0], chunk):
        d = torch.cdist(q[a:a + chunk].double(), p64, compute_mode="donot_use_mm_for_euclid_dist")
        kk = min(k + 1, p.shape[0])
        dd, ii = d.topk(kk, dim=1, largest=False, sorted=True)
        gaps = (dd[:, 1:] - dd[:, :-1]) if kk > 1 else dd.new_ones(dd.shape[0], 0)
        tol = 1e-5 * dd[:, 1:].clamp_min(1) if kk > 1 else gaps
        out_i.append(ii[:, :k]); out_d.append(dd[:, :k]); gap_ok.append((gaps > tol).all(1))  # noqa: E702
    return torch.cat(out_i), torch.cat(out_d), torch.cat(gap_ok)


def check(impl, p, q, k):
    i, d = knn_ops.knn(p, q, k, impl)
    ri, rd, clean = ref_knn(p.float(), q.float(), k)
    assert i.shape == (q.shape[0], k) and d.shape == (q.shape[0], k) and i.dtype == torch.long
    assert ((d.double() - rd).abs() <= 1e-5 * rd.clamp_min(1)).all(), float((d.double() - rd).abs().max())
    assert (i[clean] == ri[clean]).all()
    assert (d[:, 1:] >= d[:, :-1]).all()                               # ascending
    # every returned index really sits at the returned distance
    real = (p.float()[i] - q.float()[:, None]).norm(dim=-1)
    assert torch.allclose(real, d, atol=1e-5, rtol=1e-5)
    return clean.float().mean()


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n,m,k", [(2000, 2000, 16), (20000, 4096, 16), (200000, 1000, 32), (2000000, 300, 16),
                                   (131072, 1024, 32), (5120, 4096, 16)])
def test_sizes(impl, n, m, k):
    if impl == "warp" and n >= 2000000:
        pytest.skip("warp, 2M points: correct but slow scan; covered by cuda")
    g = torch.Generator(device=dev).manual_seed(n + m + k)
    clean = check(impl, torch.rand(n, 3, device=dev, generator=g), torch.rand(m, 3, device=dev, generator=g), k)
    assert clean > 0.1   # indices were really compared on a good share of queries (dense clouds have many near-ties)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n,m,k", [(1, 5, 1), (16, 3, 16), (17, 129, 16), (127, 1, 7), (129, 257, 33), (1000, 77, 64),
                                   (1025, 1, 8), (3, 1000, 2)])
def test_odd_sizes(impl, n, m, k):
    g = torch.Generator(device=dev).manual_seed(n * 7 + m)
    check(impl, torch.rand(n, 3, device=dev, generator=g), torch.rand(m, 3, device=dev, generator=g), k)


@pytest.mark.parametrize("impl", IMPLS)
def test_empty_and_too_few(impl):
    p = torch.rand(10, 3, device=dev)
    i, d = knn_ops.knn(p, torch.rand(0, 3, device=dev), 4, impl)           # no queries
    assert i.shape == (0, 4) and d.shape == (0, 4)
    with pytest.raises(ValueError):
        knn_ops.knn(p, torch.rand(5, 3, device=dev), 11, impl)              # fewer points than k
    with pytest.raises(ValueError):
        knn_ops.knn(torch.rand(0, 3, device=dev), torch.rand(5, 3, device=dev), 1, impl)


@pytest.mark.parametrize("impl", IMPLS)
def test_far_queries_and_batch_offsets(impl):
    """AeroJEPA flattens B*T frames with an offset on x: every query must stay inside its own frame."""
    g = torch.Generator(device=dev).manual_seed(3)
    frames = [torch.rand(1024, 3, device=dev, generator=g) for _ in range(5)]
    p = torch.cat([f + torch.tensor([10.0 * t, 0, 0], device=dev) for t, f in enumerate(frames)])
    q = torch.cat([torch.rand(500, 3, device=dev, generator=g) + torch.tensor([10.0 * t, 0, 0], device=dev)
                   for t in range(5)])
    i, _ = knn_ops.knn(p, q, 16, impl)
    assert ((i // 1024) == (torch.arange(2500, device=dev) // 500)[:, None]).all()
    check(impl, p, q + torch.tensor([1e3, 0, 0], device=dev), 16)          # queries far from every point


@pytest.mark.parametrize("impl", IMPLS)
def test_duplicates(impl):
    """Repeated points (ties): distances must match; indices may differ only among equal distances."""
    p = torch.rand(300, 3, device=dev).repeat(4, 1)
    check(impl, p, torch.rand(200, 3, device=dev), 16)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_precision(impl, dtype):
    """Half-precision coordinates (as under autocast) are searched in float32, like PhysicsNeMo's callers do."""
    p, q = torch.rand(5000, 3, device=dev).to(dtype), torch.rand(700, 3, device=dev).to(dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        check(impl, p, q, 16)


@pytest.mark.parametrize("impl", IMPLS)
def test_matches_physicsnemo_and_deterministic(impl):
    p, q = torch.rand(5120, 3, device=dev), torch.rand(4096, 3, device=dev)
    i0, d0 = knn_ops.knn(p, q, 16, "physicsnemo")
    i1, d1 = knn_ops.knn(p, q, 16, impl)
    i2, d2 = knn_ops.knn(p, q, 16, impl)
    assert torch.equal(i1, i2) and torch.equal(d1, d2)
    assert (i1 == i0).float().mean() > 0.999 and torch.allclose(d1, d0, atol=1e-6)


def test_split_merge_matches_single_pass():
    p, q = torch.rand(50000, 3, device=dev), torch.rand(300, 3, device=dev)
    a = knn_ops.knn_cuda(p, q, 16, splits=1)
    b = knn_ops.knn_cuda(p, q, 16, splits=37)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
