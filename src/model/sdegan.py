from torch import nn

from src.model.discriminator import Discriminator
from src.model.switching_sde import SwitchingSDE


class SDEGAN(nn.Module):
    def __init__(self, generator: SwitchingSDE, discriminator: Discriminator):
        super().__init__()

        self.generator = generator
        self.discriminator = discriminator

    def forward(self, xs, ts, **batch):
        fake = self.generator.sample(ts, xs[:, 0])

        return {
            "fake_xs": fake["xs"],
            "log_prob": fake["log_prob"],
        }
