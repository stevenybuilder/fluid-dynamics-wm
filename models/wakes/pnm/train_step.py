"""Reconstruction objective shared by the grid and Transolver predictors."""

from src.losses.reconstruction import relative_l2_mse_loss


def recon_loss(pred, true, kind):
    if kind == "mse":  # matches src/ (normalised-field MSE)
        return (pred - true).square().mean()
    return relative_l2_mse_loss(
        pred.flatten(0, -3), true.flatten(0, -3), relative_l2_weight=1.0, mse_weight=0.2
    )
