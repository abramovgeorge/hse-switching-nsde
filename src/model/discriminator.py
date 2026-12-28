import torch
import torchcde
from torch import nn

from src.model.networks import MLP


class DiscriminatorFunc(nn.Module):
    def __init__(self, module: MLP):
        super().__init__()

        self.module = module
        self.hidden_size = module.in_size - 1
        self.data_size = module.out_size // self.hidden_size - 1

    def forward(self, t, h):
        t = t.expand(h.shape[0], 1)
        th = torch.cat([t, h], dim=1)

        return self.module(th).view(h.shape[0], self.hidden_size, 1 + self.data_size)


class Discriminator(nn.Module):
    def __init__(self, func: DiscriminatorFunc, initial: MLP, readout: nn.Linear):
        super().__init__()

        self.func = func
        self.initial = initial
        self.readout = readout

    def _compute(self, ys):
        coeffs = torchcde.linear_interpolation_coeffs(ys)
        path = torchcde.LinearInterpolation(coeffs)
        h0 = self.initial(path.evaluate(path.interval[0]))
        hs = self._perform_int(path, h0)

        return self.readout(hs[:, -1]).squeeze(-1)

    def _perform_int(self, path, h0):
        return torchcde.cdeint(
            X=path,
            func=self.func,
            z0=h0,
            t=path.interval,
            method="reversible_heun",
            backend="torchsde",
            dt=1.0,
            adjoint=False,
        )

    def forward(self, xs, ts):
        t = ts[None, :, None].expand(xs.shape[0], -1, -1)
        return self._compute(torch.cat([t, xs], dim=-1))
