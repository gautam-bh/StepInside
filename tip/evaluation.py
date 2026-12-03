"""Known-region holdouts: remove target RGB before any fill/preprocessing."""
import numpy as np


def hide_region(rgba, rectangle):
    x0,y0,x1,y1 = rectangle
    if not (0 <= x0 < x1 <= rgba.shape[1] and 0 <= y0 < y1 <= rgba.shape[0]):
        raise ValueError('Holdout rectangle is outside the texture')
    mask = np.zeros(rgba.shape[:2],bool)
    mask[y0:y1,x0:x1] = True
    if not (rgba[...,3][mask] == 255).all():
        raise ValueError('Holdout must contain only observed pixels')
    hidden = rgba.copy()
    hidden[mask] = 0
    return hidden, mask


def masked_metrics(truth, prediction, mask):
    if not mask.any():
        raise ValueError('Empty evaluation mask')
    error = prediction[mask].astype(float)-truth[mask].astype(float)
    mse = float(np.mean(error**2))
    return dict(mae_255=float(np.abs(error).mean()), mse_255=mse,
                psnr_db=float(10*np.log10(255**2/mse)) if mse else None,
                pixels=int(mask.sum()))
