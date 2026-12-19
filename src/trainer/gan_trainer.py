import torch
from torch import nn

from src.metrics.tracker import MetricTracker
from src.trainer.trainer import Trainer


class GANTrainer(Trainer):
    @torch.no_grad()
    def _clip_discriminator_weights(self):
        for layer in self.model.discriminator.modules():
            if isinstance(layer, nn.Linear):
                limit = 1 / layer.out_features
                layer.weight.clamp_(-limit, limit)

    def _discriminator_step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            fake = self.model(**batch)

        real_scores = self.model.discriminator(batch["xs"], batch["ts"])
        fake_scores = self.model.discriminator(fake["fake_xs"], batch["ts"])
        loss_d = self.criterion.discriminator(real_scores, fake_scores)

        loss_d.backward()
        self.optimizer.step()
        self._clip_discriminator_weights()

        return loss_d.detach()

    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        if self.is_train:
            losses_d = [
                self._discriminator_step(batch)
                for _ in range(self.cfg_trainer.n_critic)
            ]
            batch["loss_d"] = torch.stack(losses_d).mean()
            self.optimizer.zero_grad(set_to_none=True)

        batch.update(self.model(**batch))
        batch["fake_scores"] = self.model.discriminator(batch["fake_xs"], batch["ts"])
        batch.update(self.criterion(**batch))

        if self.is_train:
            generator_params = [
                p for p in self.model.generator.parameters() if p.requires_grad
            ]
            batch["loss"].backward(inputs=generator_params)
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
        else:
            batch["real_scores"] = self.model.discriminator(batch["xs"], batch["ts"])
            batch["loss_d"] = self.criterion.discriminator(**batch)

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        metric_funcs = self.metrics["train" if self.is_train else "inference"]
        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch
