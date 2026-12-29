from math import isfinite

import numpy as np
import torch
from hydra.utils import instantiate
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import nn

from src.metrics.tracker import MetricTracker
from src.trainer.trainer import Trainer


class GANTrainer(Trainer):
    @staticmethod
    def build_optimizer(model, config):
        for key in ("d_lr_ratio", "rf_lr_ratio"):
            ratio = config.trainer[key]
            if type(ratio) not in (int, float) or not isfinite(ratio) or ratio <= 0:
                raise ValueError(f"trainer.{key} must be positive and finite")

        def trainable(*modules):
            return [
                p for module in modules for p in module.parameters() if p.requires_grad
            ]

        generator = model.generator
        groups = [
            {
                "name": "g",
                "params": trainable(generator.drift, generator.diffusion),
            },
            {
                "name": "rf",
                "params": trainable(generator.ctmc),
                "lr": config.optimizer.lr * config.trainer.rf_lr_ratio,
            },
            {
                "name": "d",
                "params": trainable(model.discriminator),
                "lr": config.optimizer.lr * config.trainer.d_lr_ratio,
            },
        ]
        return instantiate(config.optimizer, params=groups, _convert_="all")

    def _train_epoch(self, epoch):
        logs = super()._train_epoch(epoch)
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return logs

    def _evaluation_epoch(self, epoch, part, dataloader):
        if self.swa_model is None or self.swa_model.n_averaged == 0:
            return super()._evaluation_epoch(epoch, part, dataloader)

        model = self.model
        self.model = self.swa_model.module
        try:
            return super()._evaluation_epoch(epoch, part, dataloader)
        finally:
            self.model = model

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode == "train":
            for group in self.optimizer.param_groups:
                self.writer.add_scalar(f"lr_{group['name']}", group["lr"])
            if "loss_gp" in batch:
                self.writer.add_scalar("loss_gp", batch["loss_gp"].item())
        elif mode == "val":
            period = self.cfg_trainer.get("trajectory_log_period", 0)
            if period and (self._last_epoch == 1 or self._last_epoch % period == 0):
                self._log_trajectories(batch)

    @torch.no_grad()
    def _log_trajectories(self, batch):
        ts = batch["ts"]
        if "regimes" in batch:
            self._plot_trajectories("real_trajectories", ts, batch)

        with torch.random.fork_rng():
            torch.manual_seed(self.cfg_trainer.seed)
            sample = self.model.generator.sample(ts, batch["xs"][:8, 0])
        self._plot_trajectories("trajectories", ts, sample)

    def _plot_trajectories(self, name, ts, sample):
        ts = ts.cpu().numpy()
        xs = sample["xs"][:8, :, 0].cpu().numpy()
        regimes = sample["regimes"][:8].cpu().numpy()
        fig = Figure(figsize=(8, 4))
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        for x, path in zip(xs, regimes):
            for i, r in enumerate(path):
                ax.plot(ts[i : i + 2], x[i : i + 2], color=f"C{r}")
        for r in range(self.model.generator.ctmc.n_regimes):
            ax.plot([], [], color=f"C{r}", label=f"Regime {r + 1}")
        ax.legend()
        canvas.draw()
        image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        self.writer.add_image(name, image)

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

        objective = loss_d
        losses = {"loss_d": loss_d.detach()}
        if self.criterion.lambda_gp > 0:
            gp = self.criterion.gradient_penalty(
                self.model.discriminator, batch["xs"], fake["fake_xs"], batch["ts"]
            )
            objective = loss_d + self.criterion.lambda_gp * gp
            losses["loss_gp"] = gp.detach()

        objective.backward()
        self.optimizer.step()
        if self.criterion.lambda_gp == 0:
            self._clip_discriminator_weights()

        return losses

    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        if self.is_train:
            losses_d = [
                self._discriminator_step(batch)
                for _ in range(self.cfg_trainer.n_critic)
            ]
            for name in losses_d[0]:
                batch[name] = torch.stack([step[name] for step in losses_d]).mean()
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
            if self.swa_model is not None and self._last_epoch >= self.swa_start_epoch:
                self.swa_model.update_parameters(self.model)
        else:
            batch["real_scores"] = self.model.discriminator(batch["xs"], batch["ts"])
            batch["loss_d"] = self.criterion.discriminator(**batch)

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        metric_funcs = self.metrics["train" if self.is_train else "inference"]
        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch
