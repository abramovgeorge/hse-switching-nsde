import torch
from torch.utils.data import Dataset


class SwitchingOUDataset(Dataset):
    def __init__(
        self,
        n_samples: int,
        n_steps: int,
        dt: float,
        x0: float,
        theta: list[float],
        mu: list[float],
        sigma: list[float],
        Q: list[list[float]],
        pi: list[float],
        seed: int = 42,
    ):
        self.n_samples = n_samples
        self.n_steps = n_steps
        self.dt = dt
        self.x0 = x0

        self.theta = torch.tensor(theta, dtype=torch.float32)
        self.mu = torch.tensor(mu, dtype=torch.float32)
        self.sigma = torch.tensor(sigma, dtype=torch.float32)

        self.Q = torch.tensor(Q, dtype=torch.float32)
        self.pi = torch.tensor(pi, dtype=torch.float32)

        self.generator = torch.Generator().manual_seed(seed)

        self.ts = torch.arange(n_steps + 1) * dt
        self.regimes = self._sample_regimes()
        self.xs = self._sample_trajectories()

    def _sample_regimes(self):
        P = torch.matrix_exp(self.Q * self.dt)

        regimes = torch.empty(
            (self.n_samples, self.n_steps),
            dtype=torch.long,
        )

        regimes[:, 0] = torch.multinomial(
            self.pi,
            num_samples=self.n_samples,
            replacement=True,
            generator=self.generator,
        )

        for i in range(1, self.n_steps):
            probs = P[regimes[:, i - 1]]

            regimes[:, i] = torch.multinomial(
                probs,
                num_samples=1,
                generator=self.generator,
            ).squeeze(-1)

        return regimes

    def _sample_trajectories(self):
        xs = torch.empty(self.n_samples, self.n_steps + 1)
        xs[:, 0] = self.x0

        dW = (
            torch.randn(
                self.n_samples,
                self.n_steps,
                generator=self.generator,
            )
            * self.dt**0.5
        )

        for i in range(self.n_steps):
            r = self.regimes[:, i]

            drift = self.theta[r] * (self.mu[r] - xs[:, i])
            diffusion = self.sigma[r]

            xs[:, i + 1] = xs[:, i] + drift * self.dt + diffusion * dW[:, i]

        return xs.unsqueeze(-1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return {
            "ts": self.ts,
            "xs": self.xs[idx],
            "regimes": self.regimes[idx],
        }
