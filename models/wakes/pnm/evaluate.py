"""Field errors and summaries for TurtLES forecasts."""

import numpy as np
import torch

T_TOTAL = 400
WINDOWS = ((1, 50), (51, 150), (151, 300), (301, 399))
CUMULATIVE = (1, 10, 20, 50, 100, 200, 399)
DIVERGENCE = 5.0


# ----------------------------------------------------------------------------- TurtLES (official definitions)
@torch.no_grad()
def frame_errors(pred, target, eps=1e-8):
    """(N, C) each, physical units -> (rel_l2 (C,), vrmse (C,)) float64. TurtLES metrics.py:46-53."""
    pred64, target64 = pred.double(), target.double()
    err = torch.linalg.vector_norm(pred64 - target64, dim=0)
    ref = torch.linalg.vector_norm(target64, dim=0)
    fluct = torch.linalg.vector_norm(target64 - target64.mean(dim=0, keepdim=True), dim=0)
    return (err / (ref + eps)).cpu().numpy(), (err / (fluct + eps)).cpu().numpy()


def window_mean(values, lo, hi):
    """TurtLES metrics.py:125-128: mean over 1-indexed inclusive steps lo..hi. Steps without a staged truth frame
    are NaN and skipped (nan if none is scored)."""
    block = np.asarray(values, dtype=np.float64)[max(lo - 1, 0) : hi]
    block = block[~np.isnan(block)]
    return float(np.mean(block)) if block.size else float("nan")


def summarize_record(vrmse, rel_l2, channels, non_finite):
    """TurtLES metrics.py::summarize_record without spectra and timing. vrmse, rel_l2: (T, C), NaN rows = steps
    whose truth frame is not staged; windows without any scored step are left out; n/<window> = scored steps."""
    T = len(vrmse)
    vr_mean, rel_mean = vrmse.mean(1), rel_l2.mean(1)
    scored = ~np.isnan(vr_mean)
    out = {}
    wins = [(f"0_{k}", 1, min(k, T)) for k in CUMULATIVE] + [
        (f"win_{lo}_{hi}", lo, min(hi, T)) for lo, hi in WINDOWS
    ]
    for tag, lo, hi in wins:
        n = int(scored[max(lo - 1, 0) : hi].sum()) if hi >= lo else 0
        if n == 0:
            continue
        out[f"rel_l2/{tag}"] = window_mean(rel_mean, lo, hi)
        out[f"vrmse/{tag}"] = window_mean(vr_mean, lo, hi)
        out[f"n/{tag}"] = n
    hi = min(max(CUMULATIVE), T)
    for c, name in enumerate(channels):
        out[f"vrmse_channel/{name}"] = window_mean(vrmse[:, c], 1, hi)
        out[f"rel_l2_channel/{name}"] = window_mean(rel_l2[:, c], 1, hi)
    fin = rel_mean[scored]
    out["diverged"] = float(bool(non_finite) or bool(fin.size and np.nanmax(fin) > DIVERGENCE))
    return out


def aggregate(rows, prefix=""):
    """Mean over cases of every summary key (cases that score the window); cases/<key> = how many."""
    keys = sorted({k for r in rows for k in r["summary"]})
    out = {}
    for k in keys:
        v = [r["summary"][k] for r in rows if k in r["summary"]]
        out[k] = float(np.mean(v))
        if k.startswith("vrmse/win_"):
            out["cases/" + k[6:]] = len(v)
    out["num_trajectories"] = float(len(rows))
    return out
