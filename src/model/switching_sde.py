import torch
from torch import nn

from src.model.ctmc import CTMC
from src.model.networks import MLP


class SwitchingSDE(nn.Module):
    def __init__(
        self,
        drift: MLP,
        diffusion: MLP,
        ctmc: CTMC,
    ):
        super().__init__()

        self.drift = drift
        self.diffusion = diffusion
        self.ctmc = ctmc

    def forward(self, xs, **batch):
        return {
            "drift": self.drift(xs),
            "diffusion": self.diffusion(xs),
            "Q": self.ctmc.rate_matrix(),
            "pi": self.ctmc.pi,
        }

    def sample(self, ts, x0):
        batch_size = x0.shape[0]
        dt = torch.diff(ts)

        regimes, log_prob = self.ctmc.sample(ts, batch_size)

        dW = torch.randn(
            batch_size,
            len(dt),
            device=x0.device,
            dtype=x0.dtype,
        ) * torch.sqrt(dt)

        xs = [x0]

        for i in range(len(dt)):
            x = xs[-1]
            r = regimes[:, i, None]

            drift = self.drift(x).gather(1, r)
            diffusion = self.diffusion(x).gather(1, r)

            x_next = x + drift * dt[i] + diffusion * dW[:, i, None]
            xs.append(x_next)

        return {
            "xs": torch.stack(xs, dim=1),
            "regimes": regimes,
            "log_prob": log_prob,
        }

    def __str__(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        result_info = super().__str__()
        result_info += f"\nAll parameters: {all_parameters}"
        result_info += f"\nTrainable parameters: {trainable_parameters}"

        return result_info
