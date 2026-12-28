from math import isfinite

import torch
from torch import nn


class GANLoss(nn.Module):
    def __init__(self, lambda_gp=0.0):
        super().__init__()
        if not isfinite(lambda_gp) or lambda_gp < 0:
            raise ValueError("lambda_gp must be non-negative and finite")
        self.lambda_gp = lambda_gp

    def discriminator(self, real_scores, fake_scores, **batch):
        return fake_scores.mean() - real_scores.mean()

    def gradient_penalty(self, discriminator, xs, fake_xs, ts):
        eps = torch.rand(xs.shape[0], 1, 1, device=xs.device, dtype=xs.dtype)
        mixed = torch.lerp(fake_xs.detach(), xs.detach(), eps).requires_grad_()
        scores = discriminator(mixed, ts)
        gradients = torch.autograd.grad(scores.sum(), mixed, create_graph=True)[0]
        norms = gradients[:, 1:].flatten(1).norm(dim=1)
        return (norms - 1).square().mean()

    def forward(self, fake_scores, log_prob, **batch):
        loss_adv = -fake_scores.mean()
        loss_rf = -(fake_scores.detach() * log_prob).mean()

        return {
            "loss": loss_adv + loss_rf,
            "loss_adv": loss_adv,
            "loss_rf": loss_rf,
        }
