import torch
from torch import nn


class CTMC(nn.Module):
    def __init__(
        self,
        n_regimes: int,
        initial_rates: list[float],
        pi: list[float],
    ):
        super().__init__()

        self.n_regimes = n_regimes

        initial_rates = torch.tensor(initial_rates, dtype=torch.float32)
        self.log_rates = nn.Parameter(torch.log(initial_rates))

        self.register_buffer("pi", torch.tensor(pi, dtype=torch.float32))
        self.register_buffer("mask", ~torch.eye(n_regimes, dtype=torch.bool))

    def rate_matrix(self):
        Q = torch.zeros(self.n_regimes, self.n_regimes).to(self.log_rates)

        Q[self.mask] = self.log_rates.exp()
        Q = Q - torch.diag(Q.sum(dim=1))

        return Q

    def transition_matrix(self, dt):
        Q = self.rate_matrix()

        return torch.matrix_exp(Q * dt)

    def sample(self, ts, batch_size):
        dt = torch.diff(ts)
        P = self.transition_matrix(dt[:-1, None, None])

        with torch.no_grad():
            regimes = torch.empty(
                batch_size, len(dt), dtype=torch.long, device=P.device
            )
            regimes[:, 0] = torch.multinomial(self.pi, batch_size, replacement=True)

            for i in range(1, len(dt)):
                probs = P[i - 1, regimes[:, i - 1]]
                regimes[:, i] = torch.multinomial(probs, 1).squeeze(-1)

        steps = torch.arange(len(dt) - 1, device=P.device)
        transitions = P[steps, regimes[:, :-1], regimes[:, 1:]]
        log_prob = self.pi[regimes[:, 0]].log() + transitions.log().sum(dim=1)

        return regimes, log_prob
