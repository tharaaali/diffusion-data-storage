# utils/model.py
from __future__ import annotations
from typing import Optional, Dict, Any, List, Union

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import trange, tqdm

from diffusers import DDPMScheduler
from diffusers.models.embeddings import get_timestep_embedding


class ConditionalLayer(nn.Module):
    def __init__(self, num_in: int, num_out: int, time_emb_size: int, cond_emb_size: int, max_period: int):
        super().__init__()
        self.time_emb_size = time_emb_size
        self.cond_emb_size = cond_emb_size
        self.max_period = max_period

        self.time_emb = nn.Sequential(
            nn.Linear(time_emb_size, time_emb_size),
            nn.ReLU(),
            nn.Linear(time_emb_size, time_emb_size),
        )

        # y is [bs, cond_dim] and cond_dim can be unknown at init -> LazyLinear OK
        self.cond_enc = nn.Sequential(
            nn.LazyLinear(cond_emb_size),
            nn.BatchNorm1d(cond_emb_size),
            nn.ReLU(),
            nn.Linear(cond_emb_size, cond_emb_size),
            nn.BatchNorm1d(cond_emb_size),
            nn.ReLU(),
            nn.Linear(cond_emb_size, cond_emb_size),
        )

        self.lin = nn.Sequential(
            nn.Linear(num_in + time_emb_size + cond_emb_size, num_out),
            nn.BatchNorm1d(num_out),
            nn.ReLU(),
            nn.Linear(num_out, num_out),
            nn.BatchNorm1d(num_out),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        y_enc = self.cond_enc(y)
        time_enc = get_timestep_embedding(t, self.time_emb_size, max_period=self.max_period)
        time_enc = self.time_emb(time_enc)
        return self.lin(torch.cat([x, y_enc, time_enc], dim=-1))


class LastLayer(ConditionalLayer):
    def __init__(self, num_in: int, num_out: int, time_emb_size: int, cond_emb_size: int, max_period: int):
        super().__init__(num_in, num_out, time_emb_size, cond_emb_size, max_period)
        self.lin = nn.Linear(num_in + time_emb_size + cond_emb_size, num_out)


class BaseDiffusionBody(nn.Module):
    def __init__(
        self,
        max_period: int,
        num_features: int = 10,
        n_hidden: int = 100,
        depth: int = 1,
        time_emb_size: int = 10,
        cond_emb_size: int = 10,
    ):
        super().__init__()
        layers = [ConditionalLayer(num_features, n_hidden, time_emb_size, cond_emb_size, max_period)]
        for _ in range(depth):
            layers.append(ConditionalLayer(n_hidden, n_hidden, time_emb_size, cond_emb_size, max_period))
        self.layers = nn.ModuleList(layers)
        self.out = LastLayer(n_hidden, num_features, time_emb_size, cond_emb_size, max_period)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        it = iter(self.layers)
        x = next(it)(x, y, t)
        for layer in it:
            x = x + layer(x, y, t)
        return self.out(x, y, t)


class BaseDiffusion(nn.Module):
    def __init__(
        self,
        num_features: int = 10,
        max_period: int = 100,
        step_scheduler=DDPMScheduler,
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
        cond_emb_size: int = 10,
        time_emb_size: int = 10,
        body_kwargs: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
        wandb_project: Optional[str] = None,
    ):
        super().__init__()
        self.num_features = num_features

        if scheduler_kwargs is None:
            scheduler_kwargs = {"clip_sample": False}
        self.step_scheduler = step_scheduler(num_train_timesteps=max_period, **scheduler_kwargs)

        if body_kwargs is None:
            body_kwargs = {"n_hidden": 100, "depth": 2}
        body_kwargs = dict(body_kwargs)
        body_kwargs.update(
            {
                "cond_emb_size": cond_emb_size,
                "time_emb_size": time_emb_size,
                "num_features": num_features,
            }
        )

        self.body = BaseDiffusionBody(max_period=max_period, **body_kwargs)
        self.loss = nn.MSELoss()

        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.wandb_project = wandb_project
        self.optimizer = None
        self.lr_scheduler = None
        self.loss_history: list[torch.Tensor] = []

    def forward(self, X: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        X: [bs, num_features]
        y: [bs, cond_dim]
        t: [bs] int timesteps
        """
        return self.body(X, y, t)

    @torch.no_grad()
    def sample(self, y: torch.Tensor, show_progress: bool = False) -> torch.Tensor:
        x = torch.randn(y.shape[0], self.num_features, dtype=torch.float, device=self.device)
        y = y.to(self.device, dtype=torch.float32)

        iterator = enumerate(self.step_scheduler.timesteps)
        iterator = tqdm(iterator) if show_progress else iterator

        for _, t in iterator:
            tt = t.expand(y.shape[0]).to(self.device)
            residual = self(x, y, tt)
            x = self.step_scheduler.step(residual, t, x).prev_sample
        return x

    def configure_optimizer(
        self,
        learning_rate: float = 1e-3,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    ) -> None:
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate) if optimizer is None else optimizer

        if lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=[500, 700, 1000, 1500, 2000, 3000, 4000, 5000, 7000, 10000, 13000, 16000],
                gamma=0.15,
            )
        else:
            self.lr_scheduler = lr_scheduler

    def fit(self, X: torch.Tensor, y: torch.Tensor, epochs: int, batch_size: int, learning_rate: float) -> None:
        """
        Trains noise predictor eps_theta.
        X: [N, num_features]   (your target: iops/lat transformed)
        y: [N, cond_dim]       (your condition: scaled features)
        """
        self.configure_optimizer(learning_rate=learning_rate)

        X_real = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y_cond = torch.as_tensor(y, dtype=torch.float32, device=self.device)

        dataset = TensorDataset(X_real, y_cond)
        self.train(True)
        self.loss_history = []

        use_wandb = self.wandb_project is not None
        if use_wandb:
            import wandb
            wandb.login()
            wandb.init(project=self.wandb_project)
            wandb.watch(self)

        for _ in trange(epochs):
            loss_epoch = 0.0
            n_batches = 0

            for real_batch, cond_batch in DataLoader(dataset, batch_size=batch_size, shuffle=True):
                noise = torch.randn_like(real_batch)
                timesteps = torch.randint(
                    0, int(self.step_scheduler.timesteps[0]) + 1, (cond_batch.shape[0],), device=self.device
                ).long()

                noisy_batch = self.step_scheduler.add_noise(real_batch, noise, timesteps)

                self.optimizer.zero_grad(set_to_none=True)
                noise_pred = self(noisy_batch, cond_batch, timesteps)
                gen_loss = self.loss(noise, noise_pred)
                gen_loss.backward()
                self.optimizer.step()

                loss_epoch += float(gen_loss.detach().cpu())
                n_batches += 1

            self.lr_scheduler.step()
            loss = loss_epoch / max(n_batches, 1)
            self.loss_history.append(torch.tensor(loss))

            if use_wandb:
                import wandb
                wandb.log({"train_loss": loss})

        if use_wandb:
            import wandb
            wandb.finish()

        self.train(False)