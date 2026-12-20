"""Tests for query_ops.py against exact references (CPU always; GPU when CUDA is visible).

kNN: distances of the returned indices, recomputed in float64, equal the k smallest float64 distances (1e-5 x
max(1, d)); indices equal brute force wherever the sorted list has no near-tie (relative gap 1e-5); no duplicates.
Decoder: decode_fused / block_fused equal PhysicsNeMo's QueryTokenDecoder / LocalTokenCrossAttentionBlock (fp32, 1e-5).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import query_ops as qo  # noqa: E402

CUDA = torch.cuda.is_available()
DEVS = ["cpu"] + (["cuda"] if CUDA else [])


def cloud(n, kind, g, dev="cpu"):
    if kind == "uniform":
        x = torch.rand(n, 3, generator=g)
    elif kind == "blobs":                       # dense clusters + sparse background
        c = torch.rand(8, 3, generator=g)
        x = c[torch.randint(0, 8, (n,), generator=g)] + 0.01 * torch.randn(n, 3, generator=g)
        x[: n // 10] = torch.rand(n // 10, 3, generator=g)
    elif kind == "wing":                        # thin surface + boundary layer + far field (TurtLES-like)
        u = torch.rand(n, 3, generator=g)
        t = 0.06 * torch.sqrt(torch.clamp(u[:, 0] * (1 - u[:, 0]), min=0)) * 2
        off = torch.empty(n).exponential_(50.0, generator=g) * torch.sign(torch.rand(n, generator=g) - 0.5)
        x = torch.stack([u[:, 0], t * torch.sign(off) + off, u[:, 2]], 1)
        m = torch.rand(n, generator=g) < 0.3
        x[m] = torch.rand(int(m.sum()), 3, generator=g) * torch.tensor([2.0, 1.0, 1.0]) - torch.tensor([0.5, 0.5, 0.0])
    elif kind == "planar":                      # 2-D mesh lifted to z = 0
        x = torch.cat([torch.rand(n, 2, generator=g), torch.zeros(n, 1)], 1)
    else:
        raise ValueError(kind)
    return x.to(dev)


def check_knn(p, q, k, idx, dist):
    assert idx.shape == (q.shape[0], k) and dist.shape == (q.shape[0], k) and idx.dtype == torch.long
    p64, q64 = p.double().cpu(), q.double().cpu()
    idx, dist = idx.cpu(), dist.cpu().double()
    assert (idx >= 0).all() and (idx < p.shape[0]).all()
    assert (idx.sort(1).values.diff(dim=1) != 0).all(), "duplicate neighbour"
    ref_d, ref_i = torch.cdist(q64, p64).topk(min(k + 1, p.shape[0]), largest=False, sorted=True)
    got = (p64[idx] - q64[:, None]).norm(dim=-1)
    tol = 1e-5 * ref_d[:, :k].clamp(min=1)
    assert ((got - ref_d[:, :k]).abs() <= tol).all(), "not the k nearest"
    assert ((dist - got).abs() <= tol).all(), "returned distances wrong"
    gaps = ref_d.diff(dim=1) / ref_d[:, 1:].clamp(min=1e-12)
    clean = (gaps[:, : (k if p.shape[0] > k else k - 1)] > 1e-5).all(1)
    assert (idx[clean] == ref_i[clean, :k]).all()
    return int(clean.sum())


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["uniform", "blobs", "wing", "planar"])
@pytest.mark.parametrize("k", [1, 7, 16, 33, 64])
def test_grid_exact(dev, kind, k):
    g = torch.Generator().manual_seed(k)
    p, q = cloud(3000, kind, g, dev), cloud(2000, kind, g, dev)
    i, d = qo.grid_knn(p, q, k)
    assert check_knn(p, q, k, i, d) > 1000


@pytest.mark.parametrize("dev", DEVS)
def test_grid_edge_cases(dev):
    g = torch.Generator().manual_seed(0)
    p = cloud(500, "uniform", g, dev)
    far = torch.tensor([[100.0, -50.0, 3.0], [-1e3, 0.5, 0.5], [0.5, 0.5, 1e4]], device=dev)
    check_knn(p, far, 16, *qo.grid_knn(p, far, 16))                                   # queries far outside
    check_knn(p, p[:100], 16, *qo.grid_knn(p, p[:100], 16))                            # queries on points
    check_knn(p[:16], q := cloud(50, "uniform", g, dev), 16, *qo.grid_knn(p[:16], q, 16))   # N == k
    i, d = qo.grid_knn(p[:1], q, 1)                                                    # one point
    assert (i == 0).all()
    i, d = qo.grid_knn(p, q[:0], 8)                                                    # no queries
    assert i.shape == (0, 8)
    with pytest.raises(ValueError):
        qo.grid_knn(p[:5], q, 8)                                                       # k > N
    with pytest.raises(ValueError):
        qo.grid_knn(p, q, 65)
    dup = torch.cat([p[:50]] * 4)                                                      # exact ties
    i, d = qo.grid_knn(dup, q, 16)
    ref = torch.cdist(q.double(), dup.double()).topk(16, largest=False).values
    assert torch.allclose(d.double(), ref, atol=1e-5)
    same = torch.zeros(40, 3, device=dev)                                              # zero extent
    i, d = qo.grid_knn(same, q, 8)
    assert torch.allclose(d.double().cpu(), q.double().norm(dim=1, keepdim=True).cpu().expand(-1, 8), atol=1e-5)


@pytest.mark.parametrize("dev", DEVS)
def test_grid_options_same_answer(dev):
    g = torch.Generator().manual_seed(1)
    p, q = cloud(4000, "wing", g, dev), cloud(3000, "wing", g, dev)
    i0, d0 = qo.grid_knn(p, q, 16)
    for kw in [dict(per_cell=0.5), dict(per_cell=8.0), dict(sort_queries=True)]:
        i, d = qo.grid_knn(p, q, 16, **kw)
        assert torch.allclose(d, d0, atol=1e-6) and (i == i0).float().mean() > 0.999
    for cell in (0.03, 0.1, 0.4, 5.0):                                               # tiny to one-cell grids
        i, d = qo.grid_knn(p, q, 16, grid=qo.build_grid(p, cell=cell))
        assert torch.allclose(d, d0, atol=1e-6)
    i, d, rings = qo.grid_knn(p, q, 16, return_rings=True)
    assert rings.min() >= 1


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["uniform", "wing"])
def test_warp_grid(dev, kind):
    pytest.importorskip("warp")
    g = torch.Generator().manual_seed(2)
    p, q = cloud(3000, kind, g, dev), cloud(1000, kind, g, dev)
    for k in (1, 16, 33):
        assert check_knn(p, q, k, *qo.knn_warp_grid(p, q, k)) > 700


def _decoder(seed=0, D=32, H=4, k=8, chunk=97):
    from physicsnemo.experimental.models.aerojepa import QueryTokenDecoder
    torch.manual_seed(seed)
    dec = QueryTokenDecoder(token_dim=D, query_dim=3, hidden_dim=D, num_layers=2, out_dim=5, use_sdf=True, cond_dim=1,
                            pe_num_bands=16, cross_attention_heads=H, cross_attention_layers=2, cross_attention_k=k,
                            query_chunk_size=chunk).eval()
    with torch.no_grad():                       # non-trivial weights everywhere (some heads start at zero)
        for prm in dec.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    return dec


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("knn", ["grid", "brute"])
def test_decode_fused_matches_physicsnemo(dev, knn):
    from physicsnemo.experimental.models.aerojepa import TokenSet
    D = 128 if dev == "cuda" else 32
    dec = _decoder(D=D, H=4, k=16 if dev == "cuda" else 8).to(dev)
    g = torch.Generator().manual_seed(3)
    coords, q = cloud(700, "wing", g, dev), cloud(1500, "wing", g, dev)
    feats = torch.randn(700, D, generator=g).to(dev)
    sdf, cond = torch.rand(1500, 1, generator=g).to(dev), torch.rand(1500, 1, generator=g).to(dev)
    with torch.no_grad():
        ref, _ = dec(query_pos=q, query_sdf=sdf, target_tokens=TokenSet(features=feats, coords=coords), cond=cond)
        got = qo.decode_fused(dec, feats, coords, q, sdf, cond, knn=knn)
    assert (got - ref).abs().max().item() < 1e-5 * max(1.0, ref.abs().max().item())


@pytest.mark.parametrize("dev", DEVS)
def test_block_fused_matches_physicsnemo(dev):
    dec = _decoder(D=128, H=4, k=16).to(dev)
    blk = dec.cross_blocks[0]
    g = torch.Generator().manual_seed(4)
    kc, qc = cloud(1024, "uniform", g, dev), cloud(4096, "uniform", g, dev)
    feats, x = torch.randn(1024, 128, generator=g).to(dev), torch.randn(4096, 128, generator=g).to(dev)
    idx = qo.grid_knn(kc, qc, 16)[0]
    with torch.no_grad():
        ref = blk(x, qc, feats, kc, precomputed_idx=idx)
        got = qo.block_fused(blk, x, qc, kc, idx, *qo.kv_cache(blk, feats))
    assert (got - ref).abs().max().item() < 1e-5 * max(1.0, ref.abs().max().item())


def test_decode_fused_inference_only():
    dec = _decoder()
    with pytest.raises(RuntimeError):
        qo.decode_fused(dec, torch.randn(50, 32), torch.rand(50, 3), torch.rand(10, 3), torch.rand(10, 1), torch.rand(10, 1))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_grid_large_matches_brute_cuda():
    import knn_ops
    g = torch.Generator().manual_seed(5)
    for M, Q in [(65536, 1_000_000), (1024, 200_000)]:
        p, q = cloud(M, "wing", g, "cuda"), cloud(Q, "wing", g, "cuda")
        i, d = qo.grid_knn(p, q, 16)
        bi, bd = knn_ops.knn(p, q, 16, "cuda")
        assert ((d - bd).abs() <= 1e-5 * bd.clamp(min=1)).all()
        assert (i == bi).float().mean().item() > 0.999
