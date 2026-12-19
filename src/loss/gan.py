from torch import nn


class GANLoss(nn.Module):
    def __init__(self, lambda_rf: float = 1.0):
        super().__init__()
        self.lambda_rf = lambda_rf

    def discriminator(self, real_scores, fake_scores, **batch):
        return fake_scores.mean() - real_scores.mean()

    def forward(self, fake_scores, log_prob, **batch):
        loss_adv = -fake_scores.mean()
        loss_rf = -(fake_scores.detach() * log_prob).mean()
        loss_rf_weighted = self.lambda_rf * loss_rf

        return {
            "loss": loss_adv + loss_rf_weighted,
            "loss_adv": loss_adv,
            "loss_rf": loss_rf,
            "loss_rf_weighted": loss_rf_weighted,
        }
