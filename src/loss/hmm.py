import torch
from torch import nn
from torch.distributions import Normal


class HMMNLL(nn.Module):
    def _log_emissions(self, xs, drift, diffusion, dt):
        mean = xs[:, :-1] + drift[:, :-1] * dt
        std = diffusion[:, :-1] * torch.sqrt(dt)

        return Normal(mean, std).log_prob(xs[:, 1:])

    def _forward_algorithm(self, log_b, log_P, log_pi):
        log_alpha = log_pi + log_b[:, 0]

        for i in range(1, log_b.shape[1]):
            log_alpha = log_b[:, i] + torch.logsumexp(
                log_alpha.unsqueeze(-1) + log_P[i - 1],
                dim=1,
            )

        return torch.logsumexp(log_alpha, dim=-1)

    def forward(self, xs, ts, drift, diffusion, Q, pi, **batch):
        dt = torch.diff(ts)

        P = torch.matrix_exp(Q * dt[:-1, None, None])

        log_b = self._log_emissions(
            xs,
            drift,
            diffusion,
            dt[None, :, None],
        )

        log_likelihood = self._forward_algorithm(
            log_b,
            P.log(),
            pi.log(),
        )

        return {"loss": -log_likelihood.mean()}
