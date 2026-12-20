"""Architecture arms for the SuperWing matrix. Each arm = aj_sig0.001 + ONE change,
applied after the stock model is built (stock runs never call this file).

pool   : learned pooling in both encoders (idea of project/pnm/model.py LearnedPool):
         MLP on each cluster point's features + offset from the token centre in units
         of the cluster radius (+ log radius), mean + max pool, linear -> token_dim.
         Replaces the stock mean of RAW point inputs; feature_in becomes identity.
global : every other predictor self-block (1, 3, 5) gets a full-attention sublayer
         over all target tokens (pre-LN, F.scaled_dot_product_attention, zero-init
         output, so it starts as the stock local block).
msdec  : decoder reads the same k nearest tokens, but each token now carries the
         predictor state after blocks 2 and 4 and the context-encoder output
         (k=8 nearest context tokens, mean) fused in by a zero-init linear. Fused per
         token before the decoder's kNN read, so cost per query is unchanged; the
         latent-matching target still sees the stock predictor output.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityIn(nn.Module):
    """Stands in for feature_in; keeps .in_features for build_target_token_coords."""

    def __init__(self, in_features):
        super().__init__()
        self.in_features = int(in_features)

    def forward(self, x):
        return x


class ClusterPool(nn.Module):
    def __init__(self, in_dim, d):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(in_dim + 4, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Linear(2 * d, d)

    def forward(self, pos, feat, centres, idx):
        rel = pos[idx] - centres[:, None]  # (M,k,3)
        rad = rel.norm(dim=-1).mean(1, keepdim=True)[..., None] + 1e-6  # (M,1,1)
        geo = torch.cat([rel / rad, rad.log().expand(-1, idx.shape[1], 1)], -1)
        h = self.point(torch.cat([feat[idx], geo.to(feat.dtype)], -1))
        return self.out(torch.cat([h.mean(1), h.amax(1)], -1))


def _tokenize_pooled(self, *, point_positions, point_features):
    coords, _, idx = self.tokenizer.tokenize_with_clusters(
        point_positions=point_positions, point_features=point_features
    )
    if idx is None:  # fewer points than tokens: each point is its own cluster
        idx = torch.arange(point_positions.shape[0], device=point_positions.device)[:, None]
    return coords, self.learned_pool(point_positions, point_features, coords, idx)


def add_pool(model):
    for name in ("context_encoder", "target_encoder"):
        enc = getattr(model.trunk, name).encoder
        assert enc.graph_pool is None
        in_dim, d = enc.feature_in.in_features, enc.feature_in.out_features
        enc.learned_pool = ClusterPool(in_dim, d)
        enc.feature_in = IdentityIn(in_dim)
        enc._tokenize_single = types.MethodType(_tokenize_pooled, enc)


class GlobalAttn(nn.Module):
    def __init__(self, inner, dim, heads):
        super().__init__()
        self.inner, self.h = inner, int(heads)
        self.norm, self.qkv = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.neighbor_k = getattr(inner, "neighbor_k", None)

    def forward(self, x, coords, *a, batch_ids=None, **kw):
        x = self.inner(x, coords, *a, batch_ids=batch_ids, **kw)
        T, D = x.shape[-2], x.shape[-1]
        q, k, v = self.qkv(self.norm(x)).reshape(-1, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        mask = None
        if batch_ids is not None:  # block-diagonal: attend within the same case only
            mask = batch_ids.reshape(-1)[:, None] == batch_ids.reshape(-1)[None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.proj(y.transpose(1, 2).reshape(x.shape))


def add_global(model, heads=4):
    p = model.predictor
    for i in range(1, len(p.self_blocks), 2):
        p.self_blocks[i] = GlobalAttn(p.self_blocks[i], p.hidden_dim, heads)


class MSFuse(nn.Module):
    def __init__(self, hid, ctx_dim, d, k=8):
        super().__init__()
        self.k = k
        self.n2, self.n4, self.nc = nn.LayerNorm(hid), nn.LayerNorm(hid), nn.LayerNorm(ctx_dim)
        self.lin = nn.Linear(2 * hid + ctx_dim, d)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.cache = {}

    def fuse(self, feats, coords):
        from physicsnemo.nn.functional import knn

        c = self.cache
        ctx = c["ctx"]
        idx, _ = knn(
            points=ctx.coords.reshape(-1, 3).float(),
            queries=coords.reshape(-1, 3).float(),
            k=min(self.k, ctx.coords.reshape(-1, 3).shape[0]),
        )
        cf = ctx.features.reshape(-1, ctx.features.shape[-1])[idx.long()].float().mean(1)
        # fp32 inside: eval decodes outside autocast (inference._predict_one_case)
        extra = torch.cat([self.n2(c["h2"].float()), self.n4(c["h4"].float()), self.nc(cf)], -1)
        return feats + self.lin(extra.reshape(*feats.shape[:-1], -1)).to(feats.dtype)


def add_msdec(model):
    p = model.predictor
    assert len(p.cross_blocks) >= 4
    fuse = MSFuse(
        p.hidden_dim,
        model.trunk.context_encoder.encoder.feature_in.out_features
        if hasattr(model.trunk.context_encoder.encoder.feature_in, "out_features")
        else p.token_dim,
        p.token_dim,
    )
    model.ms_fuse = fuse
    p.cross_blocks[1].register_forward_hook(lambda m, i, o: fuse.cache.__setitem__("h2", o))
    p.cross_blocks[3].register_forward_hook(lambda m, i, o: fuse.cache.__setitem__("h4", o))
    p.register_forward_pre_hook(
        lambda m, a, kw: fuse.cache.__setitem__("ctx", kw["context_tokens"]), with_kwargs=True
    )
    from physicsnemo.experimental.models.aerojepa import TokenSet

    for name in ("decode_field", "decode_field_chunked"):
        orig = getattr(model, name)

        def wrapped(*a, _orig=orig, target_tokens, **kw):
            f = fuse.fuse(target_tokens.features, target_tokens.coords)
            tt = TokenSet(
                features=f,
                coords=target_tokens.coords,
                mask=target_tokens.mask,
                global_token=target_tokens.global_token,
            )
            return _orig(*a, target_tokens=tt, **kw)

        setattr(model, name, wrapped)


def apply_arms(model, arms):
    for a in arms:
        {"pool": add_pool, "global": add_global, "msdec": add_msdec}[a](model)
    return model
