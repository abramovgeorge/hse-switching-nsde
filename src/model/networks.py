from __future__ import annotations

from torch import nn
from torch.nn import functional as F


class LipSwish(nn.Module):
    def forward(self, x):
        return 0.909 * F.silu(x)


class MLP(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        mlp_size: int = 32,
        num_layers: int = 2,
        output_activation: nn.Module | None = None,
    ):
        super().__init__()

        self.in_size = in_size
        self.out_size = out_size

        layers = [
            nn.Linear(in_size, mlp_size),
            LipSwish(),
        ]

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(mlp_size, mlp_size))
            layers.append(LipSwish())

        layers.append(nn.Linear(mlp_size, out_size))

        if output_activation is not None:
            layers.append(output_activation)

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
