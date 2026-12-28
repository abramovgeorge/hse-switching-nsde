import torch

from src.metrics.base_metric import BaseMetric


class TrajectoryMetric(BaseMetric):
    def __call__(self, xs, fake_xs):
        return self.by_time(xs, fake_xs).mean().item()


class W1Metric(TrajectoryMetric):
    def by_time(self, xs, fake_xs):
        real = xs.sort(dim=0).values
        fake = fake_xs.sort(dim=0).values
        return (real - fake).abs().mean(dim=0)


class KSStat(TrajectoryMetric):
    def by_time(self, xs, fake_xs):
        real = xs.movedim(0, -1).contiguous().sort().values
        fake = fake_xs.movedim(0, -1).contiguous().sort().values
        grid = torch.cat([real, fake], dim=-1)
        real_cdf = torch.searchsorted(real, grid, right=True) / real.shape[-1]
        fake_cdf = torch.searchsorted(fake, grid, right=True) / fake.shape[-1]
        return (real_cdf - fake_cdf).abs().amax(dim=-1)


class PICP(TrajectoryMetric):
    def __init__(self, prob, name):
        super().__init__(name)
        self.prob = prob

    def by_time(self, xs, fake_xs):
        tail = (1 - self.prob) / 2
        quantiles = fake_xs.new_tensor([tail, 1 - tail])
        low, high = torch.quantile(fake_xs, quantiles, dim=0)
        return ((low <= xs) & (xs <= high)).float().mean(dim=0)


class SampleMomentAE(TrajectoryMetric):
    def __init__(self, p, name, central=False):
        super().__init__(name)
        self.p = p
        self.central = central

    def _moment(self, xs):
        if self.central:
            xs = xs - xs.mean(dim=0, keepdim=True)
        return xs.pow(self.p).mean(dim=0)

    def by_time(self, xs, fake_xs):
        return (self._moment(xs) - self._moment(fake_xs)).abs()


class MAE(TrajectoryMetric):
    def by_time(self, xs, fake_xs):
        return (xs - fake_xs.mean(dim=0)).abs().sum(dim=-1).mean(dim=0)


class MSE(TrajectoryMetric):
    def by_time(self, xs, fake_xs):
        return (xs - fake_xs.mean(dim=0)).square().sum(dim=-1).mean(dim=0)


class OneTimeCovariance(BaseMetric):
    def __init__(self, key, name):
        super().__init__(name)
        self.key = key

    def __call__(self, **batch):
        increments = batch[self.key].diff(dim=1)
        centered = increments - increments.mean(dim=1, keepdim=True)
        return centered.square().mean().item()
