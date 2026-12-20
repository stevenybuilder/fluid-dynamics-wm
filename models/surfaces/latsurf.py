"""Surface encoder and point-query decoder shared by all three aerodynamic benchmarks.
  encoder : context cells (xyz, normals) -> voxel features -> 3D conv encoder -> latent lattice (gx, gy, gz, d)
  query   : trilinear lattice read + Fourier(xyz) + query normal            (arm "lattice as-is")
            + local geometry: multi-scale k-nearest context cells around the query (LS_GEO=1)
  decoder : MLP                                                              (LS_ATTN=0)
            or anchor attention: every query attends to M anchor queries, anchors attend to each other (LS_ATTN=1)
The training scripts set the geometry, attention and conditioning options for each comparison."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import physicsnemo

BOX = torch.tensor([[-1.1, 1.1], [-0.6, 0.6], [-0.6, 0.6]])  # isotropically scaled car frame (x longest)


def mlp(i, h, o, n=2):
    L, d = [], i
    for _ in range(n):
        L += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*L, nn.Linear(d, o))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b, self.n1, self.n2 = (
            nn.Conv3d(c, c, 3, padding=1),
            nn.Conv3d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.GroupNorm(8, c),
        )

    def forward(self, x):
        return x + self.b(F.gelu(self.n2(self.a(F.gelu(self.n1(x))))))


class AnchorBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = mlp(d, 2 * d, d, 1)

    def forward(self, x, m):  # x (1, n, d); the first m tokens are anchors: keys and values are anchors only
        h = self.n1(x)
        x = x + self.att(h, h[:, :m], h[:, :m], need_weights=False)[0]
        return x + self.ff(self.n2(x))


class LatSurf(physicsnemo.Module):
    def __init__(
        self,
        vox=(96, 48, 48),
        stride=4,
        d=16,
        width=64,
        hidden=256,
        out_dim=4,
        geo=0,
        attn=0,
        k=16,
        anchors=1024,
        blocks=3,
        nfreq=6,
        use_latent=1,
        lat_gate=0,
        cond_q=0,
    ):
        super().__init__()
        assert stride in (4, 8)
        self.vox, self.stride, self.d, self.geo, self.attn, self.k, self.anchors, self.nfreq = (
            tuple(vox),
            stride,
            d,
            geo,
            attn,
            k,
            anchors,
            nfreq,
        )
        self.use_latent = (
            use_latent  # 0 = control: the lattice read is zeroed (position + local geometry only)
        )
        self.gate_hold = False
        self.cond_q = cond_q  # 1: the flow condition (angle, Mach) is also fed to the decoder at every query, not only through the lattice
        self._cq = None
        self.lat_gate = lat_gate  # attention decoder only. 1: lattice read enters as a normalised, zero-initialised residual; 2: through a learned per-query gate
        c1, c2, c3 = width, 2 * width, 4 * width
        self.stem = nn.Sequential(nn.Conv3d(8, c1, 3, padding=1), Res(c1))
        self.d1 = nn.Sequential(nn.Conv3d(c1, c2, 2, stride=2), Res(c2))
        self.d2 = nn.Sequential(nn.Conv3d(c2, c3, 2, stride=2), Res(c3), Res(c3))
        self.d3 = nn.Sequential(nn.Conv3d(c3, c3, 2, stride=2), Res(c3))  # global context at stride 8
        self.up = nn.ConvTranspose3d(c3, c3, 2, stride=2)
        self.cond = nn.Linear(3, c3)
        self.to_lat = nn.Conv3d(c3, d, 1) if stride == 4 else None
        self.to_lat8 = nn.Conv3d(c3, d, 1) if stride == 8 else None
        qin = d + 3 + 6 * nfreq + 3 + 3 * cond_q
        if geo:
            self.pt = nn.ModuleList([mlp(8, 64, 64, 1) for _ in range(2)])
            qin += 2 * 128
        if attn:
            assert not lat_gate or use_latent
            self.inp = mlp(qin - (d if lat_gate else 0), hidden, hidden, 1)
            if lat_gate:  # the model starts exactly as the no-lattice one; the lattice comes in only where it lowers the loss
                self.zproj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden))
                if lat_gate == 1:
                    nn.init.zeros_(self.zproj[1].weight)
                    nn.init.zeros_(self.zproj[1].bias)
                elif (
                    lat_gate == 4
                ):  # plain additive fusion at matched scale (feature-pyramid lateral): both branches layer-normalised
                    self.hn, self.zn = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
                elif (
                    lat_gate in (2, 3)
                ):  # (4 = plain normalised additive fusion: default init, no gate) 2 = per-query gate from the local embedding; 3 = per-channel gate that also reads the lattice value. Both start nearly closed (sigmoid(-4) = 0.018)
                    self.gate = nn.Linear(hidden, 1) if lat_gate == 2 else nn.Linear(2 * hidden, hidden)
                    nn.init.zeros_(self.gate.weight)
                    nn.init.constant_(self.gate.bias, -4.0)
            self.blocks = nn.ModuleList([AnchorBlock(hidden, 4) for _ in range(blocks)])
            self.head = mlp(hidden, hidden, out_dim, 1)
        else:
            self.head = mlp(qin, hidden, out_dim, 4)

    def latent_numbers(self):
        g = [v // self.stride for v in self.vox]
        return g[0] * g[1] * g[2] * self.d

    def _norm(self, p):  # -> [-1, 1] inside BOX
        b = BOX.to(p)
        return (2 * (p - b[:, 0]) / (b[:, 1] - b[:, 0]) - 1).clamp(-1, 1)

    def encode(self, cpos, cnrm, cond):
        gx, gy, gz = self.vox
        u = (self._norm(cpos) + 1) / 2
        ijk = (u * torch.tensor([gx, gy, gz], device=u.device)).long()
        ijk = torch.minimum(ijk, torch.tensor([gx - 1, gy - 1, gz - 1], device=u.device))
        flat = (ijk[:, 0] * gy + ijk[:, 1]) * gz + ijk[:, 2]
        frac = u * torch.tensor([gx, gy, gz], device=u.device) - ijk - 0.5
        feat = torch.cat([torch.ones_like(u[:, :1]), cnrm, frac], -1).float()  # count, normal, in-cell offset
        acc = torch.zeros(gx * gy * gz, 7, device=u.device).index_add_(0, flat, feat)
        cnt = acc[:, :1]
        v = torch.cat([torch.log1p(cnt), acc[:, 1:] / cnt.clamp_min(1), (cnt > 0).float()], -1)  # 8 channels
        x = v.t().reshape(1, 8, gx, gy, gz)
        s1 = self.stem(x)
        s2 = self.d1(s1)
        s4 = self.d2(s2)
        s8 = self.d3(s4)
        s8 = s8 + self.cond(cond.reshape(1, 3).float())[:, :, None, None, None]
        if self.stride == 8:
            return self.to_lat8(s8)
        return self.to_lat(s4 + self.up(s8))

    knn_fn = None  # optional (points, queries, k) -> (idx, dist); None = torch.cdist + topk. Not part of the weights.

    def _local(self, q, qn, cpos, cnrm):
        out = []
        for s, net in enumerate(
            self.pt
        ):  # scale 0: all context cells; scale 1: every 8th (about 2x the radius)
            cp, cn = (cpos, cnrm) if s == 0 else (cpos[::8], cnrm[::8])
            if self.knn_fn is None:
                dist, idx = torch.cdist(q, cp).topk(self.k, dim=1, largest=False)
            else:  # same contract: k nearest context cells, ascending (gpu/knn_ops.py: CUDA C++ or Warp kernel)
                idx, dist = self.knn_fn(cp.float(), q.float(), self.k)
            r = dist[:, -1:].clamp_min(1e-6)
            rel = (cp[idx] - q[:, None]) / r[:, :, None]
            f = torch.cat(
                [rel, cn[idx], (cn[idx] * qn[:, None]).sum(-1, keepdim=True), (dist / r)[:, :, None]], -1
            )
            h = net(f)
            out += [h.max(1)[0], h.mean(1) * torch.log(r * 100 + 1)]  # the radius itself is a density feature
        return torch.cat(out, -1)

    def qfeat(self, lat, q, qn, cpos, cnrm):
        g = self._norm(q)
        z = F.grid_sample(
            lat.float(),
            g[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        z = z.reshape(self.d, -1).t()
        fr = 2.0 ** torch.arange(self.nfreq, device=q.device) * math.pi
        a = g[:, :, None] * fr
        f = [z, g, torch.sin(a).flatten(1), torch.cos(a).flatten(1), qn]
        if self.cond_q:
            f.append(self._cq.to(q.dtype).expand(len(q), 3))
        if self.geo:
            f.append(self._local(q, qn, cpos, cnrm))
        return torch.cat(f, -1)

    def decode(self, lat, q, qn, cpos, cnrm, chunk=16384):
        if not self.attn:
            return torch.cat(
                [
                    self.head(self.qfeat(lat, q[i : i + chunk], qn[i : i + chunk], cpos, cnrm))
                    for i in range(0, len(q), chunk)
                ]
            )
        m = min(self.anchors, len(q))
        ai = torch.linspace(
            0, len(q) - 1, m, device=q.device
        ).long()  # queries arrive in random order: an even spread

        def embed(qq, nn_):
            f = self.qfeat(lat, qq, nn_, cpos, cnrm)
            if not self.lat_gate:
                return self.inp(f)
            h, zc = self.inp(f[:, self.d :]), self.zproj(f[:, : self.d])
            if self.lat_gate == 4:
                h, zc = self.hn(h), self.zn(zc)
            if self.lat_gate in (2, 3):
                gt = torch.sigmoid(self.gate(h if self.lat_gate == 2 else torch.cat([h, zc], -1)))
                zc = gt * zc
                self.gstat_gate = gt.detach().mean()
            if self.gate_hold:  # staged training: the lattice path is held shut while the local path trains
                zc = zc * 0.0
            self.gstat_ratio = zc.detach().norm(dim=-1).mean() / h.detach().norm(dim=-1).mean().clamp_min(
                1e-8
            )  # lattice share of the query embedding
            return h + zc

        ha = embed(q[ai], qn[ai])
        out = []
        for i in range(0, len(q), chunk):
            x = torch.cat([ha, embed(q[i : i + chunk], qn[i : i + chunk])])[None]
            for b in self.blocks:
                x = b(x, m)
            out.append(self.head(x[0, m:]))
        return torch.cat(out)

    def forward(self, cpos, cnrm, cond, q, qn, chunk=16384):
        self._cq = cond.reshape(1, 3)
        lat = (
            self.encode(cpos, cnrm, cond)
            if self.use_latent
            else torch.zeros(1, self.d, 2, 2, 2, device=q.device)
        )
        return self.decode(lat, q, qn, cpos, cnrm, chunk)
