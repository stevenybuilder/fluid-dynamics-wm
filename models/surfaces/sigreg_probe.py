"""SIGReg diagnostics: statistic vs a Gaussian reference, and gradient ratios.

Standalone on purpose: depends only on torch, so it works on SuperWing,
cylinder-flow and TurtLES checkpoints alike. Pass any SIGReg callable
``sigreg_fn(tokens[, mask]) -> scalar`` (e.g. the AeroJEPA recipe's
``src.losses.build_sigreg_from_config(cfg.training.loss.sigreg)``).

    S      = sigreg_fn(h)                       on the model's tokens h
    S_ref  = mean_k sigreg_fn(z_k), z_k ~ N(0, I) with h's exact shape (same
             token count, token dim and mask), and the same sigreg_fn, hence
             the same number of projections / knots
    ratio_weighted   = ||d(w_s*L_sig)/dh|| / ||d(w_r*L_rec)/dh||
    ratio_unweighted = ||dL_sig/dh||      / ||dL_rec/dh||

``h`` must be a non-leaf tensor of the live graph and ``recon_loss`` must
still have its graph (call before ``backward``); both grads use
``retain_graph=True`` so the training backward still works afterwards.
If ``recon_loss`` does not depend on ``h`` (e.g. AeroJEPA target-encoder
tokens: the decoder reads predictor tokens, not target tokens), the recon
grad is reported as exactly 0, ``rec_depends_on_tokens`` is False and the
ratios are ``inf``.

Example (any recipe; the SuperWing trainer exposes this as
``train_matrix.py --run aj_sig0.001 --probe-ckpt <ckpt>``):

    import torch, sigreg_probe
    model.load_state_dict(torch.load(ckpt)["model"])
    out = model(batch)                         # keep the graph
    h = out.target_tokens.features             # tokens SIGReg acts on
    l_rec = recon_loss_fn(out.pred_field, batch["target"])
    d = sigreg_probe.sigreg_diagnostics(h, l_rec, sigreg_fn,
                                        weight_sig=1e-3, weight_rec=1.0)
    print(d)

CLI self-test (synthetic tensors only): ``python sigreg_probe.py --selftest``.
"""

from __future__ import annotations

import math
import time

import torch


def _call(sigreg_fn, x, mask):
    return sigreg_fn(x, mask) if mask is not None else sigreg_fn(x)


@torch.no_grad()
def reference_statistic(sigreg_fn, tokens, mask=None, n_draws: int = 8) -> float:
    """Mean SIGReg statistic of ``n_draws`` fresh N(0, I) tensors shaped like
    ``tokens`` (same sample count, dim, mask, projections). Runs in the
    caller's autocast context so the dtype path matches the training S."""
    vals = []
    for _ in range(int(n_draws)):
        z = torch.randn(tokens.shape, device=tokens.device, dtype=torch.float32)
        vals.append(float(_call(sigreg_fn, z.to(tokens.dtype), mask)))
    return float(sum(vals) / len(vals))


def _grad_norm(loss, tokens):
    if loss is None or not getattr(loss, "requires_grad", False):
        return 0.0, False
    (g,) = torch.autograd.grad(loss, tokens, retain_graph=True, allow_unused=True)
    if g is None:
        return 0.0, False
    return float(g.float().norm()), True


def _ratio(a, b):
    return a / b if b > 0 else math.inf


def sigreg_diagnostics(
    tokens: torch.Tensor,
    recon_loss: torch.Tensor,
    sigreg_fn,
    weight_sig: float,
    weight_rec: float,
    n_ref_draws: int = 8,
    *,
    mask: torch.Tensor | None = None,
    extra_losses: dict | None = None,
) -> dict:
    """Return S, S_ref, weights, grad norms and grad ratios at ``tokens``.

    ``extra_losses``: optional ``{name: (loss, weight)}``; adds
    ``ratio_weighted_sig_over_<name>`` and the unweighted version (use it for
    the latent-matching term, the term SIGReg actually competes with on
    AeroJEPA target tokens)."""
    if tokens.is_leaf and not tokens.requires_grad:
        raise ValueError("tokens must be part of the autograd graph")
    t0 = time.perf_counter()
    l_sig = _call(sigreg_fn, tokens, mask)
    g_sig, _ = _grad_norm(l_sig, tokens)
    g_rec, dep = _grad_norm(recon_loss, tokens)
    s_ref = reference_statistic(sigreg_fn, tokens.detach(), mask, n_ref_draws)
    ws, wr = float(weight_sig), float(weight_rec)
    out = {
        "S": float(l_sig.detach()),
        "S_ref": s_ref,
        "S_minus_S_ref": float(l_sig.detach()) - s_ref,
        "weight_sig": ws,
        "weight_rec": wr,
        "grad_sig": g_sig,
        "grad_rec": g_rec,
        "rec_depends_on_tokens": dep,
        "ratio_weighted": _ratio(abs(ws) * g_sig, abs(wr) * g_rec),
        "ratio_unweighted": _ratio(g_sig, g_rec),
        "n_tokens": int(tokens.shape[-2]),
        "token_dim": int(tokens.shape[-1]),
    }
    for name, (loss, w) in (extra_losses or {}).items():
        g, d = _grad_norm(loss, tokens)
        out[f"grad_{name}"] = g
        out[f"{name}_depends_on_tokens"] = d
        out[f"ratio_weighted_sig_over_{name}"] = _ratio(abs(ws) * g_sig, abs(float(w)) * g)
        out[f"ratio_unweighted_sig_over_{name}"] = _ratio(g_sig, g)
    if tokens.is_cuda:
        torch.cuda.synchronize(tokens.device)
    out["probe_ms"] = 1e3 * (time.perf_counter() - t0)
    return out


class RunningReference:
    """Running mean of S_ref over fresh Gaussian draws (for dual ascent).
    State is two floats so it checkpoints trivially."""

    def __init__(self, mean: float = 0.0, count: int = 0):
        self.mean, self.count = float(mean), int(count)

    def update(self, sigreg_fn, tokens, mask=None, n_draws: int = 1) -> float:
        v = reference_statistic(sigreg_fn, tokens, mask, n_draws)
        self.count += int(n_draws)
        self.mean += (v - self.mean) * int(n_draws) / self.count
        return self.mean

    def state_dict(self):
        return {"mean": self.mean, "count": self.count}


def _selftest():
    torch.manual_seed(0)

    class EP(torch.nn.Module):  # minimal Epps-Pulley SIGReg, same form as the recipe
        def __init__(self, num_proj=256, knots=17):
            super().__init__()
            t = torch.linspace(0, 3, knots)
            w = torch.full((knots,), 3 / (knots - 1))
            w[[0, -1]] /= 2
            self.register_buffer("t", t)
            self.register_buffer("phi", (-t.square() / 2).exp())
            self.register_buffer("w", w * self.phi)
            self.num_proj = num_proj

        def forward(self, x, mask=None):
            A = torch.randn(x.shape[-1], self.num_proj, device=x.device, dtype=x.dtype)
            A = A / A.norm(dim=0, keepdim=True)
            xt = (x @ A).unsqueeze(-1) * self.t
            err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()
            return (err @ self.w).mean() * x.shape[-2]

    sig = EP()
    W = torch.randn(64, 128, requires_grad=True)
    h = torch.randn(512, 64) @ W  # non-leaf, non-Gaussian scale
    rec = (h.mean(0) - 1).square().mean()
    d = sigreg_diagnostics(h, rec, sig, 1e-3, 1.0)
    assert d["rec_depends_on_tokens"] and d["S"] > d["S_ref"] > 0, d
    h2 = torch.randn(512, 64).requires_grad_() * 1.0
    d2 = sigreg_diagnostics(h2, (W**2).sum(), sig, 1e-3, 1.0)  # rec independent of h2
    assert not d2["rec_depends_on_tokens"] and d2["ratio_weighted"] == math.inf, d2
    rr = RunningReference()
    for _ in range(4):
        rr.update(sig, h.detach(), n_draws=2)
    print(
        {
            "nongauss": {k: d[k] for k in ("S", "S_ref", "ratio_weighted", "ratio_unweighted")},
            "gauss_tokens_S": d2["S"],
            "S_ref_running": rr.mean,
            "ok": True,
        }
    )


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
