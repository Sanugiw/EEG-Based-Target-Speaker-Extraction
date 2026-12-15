"""Training objective: mean-squared error of the predicted diffusion velocity (Extractor.loss).

Kept as its own module so the loss can be extended without touching the model; the baseline uses only this.
"""
import torch.nn.functional as F


def v_loss(v_pred, v_target):
    return F.mse_loss(v_pred.float(), v_target.float())
