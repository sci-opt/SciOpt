"""Deterministic linear head surrogate for ablation studies.

Replaces the Bayesian VBLL head with a simple deterministic linear layer,
keeping the same backbone (MLP or LLM). This isolates the contribution of
Bayesian uncertainty from the VBLL head.

Predictions return zero variance (no uncertainty quantification).
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler

from botorch.posteriors import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal

from sciopt.surrogate_models.gp import SurrogateModel


class DeterministicPosterior(GPyTorchPosterior):
    """Wrap deterministic predictions as a degenerate posterior (near-zero variance)."""

    def __init__(self, mean: torch.Tensor, variance: torch.Tensor):
        cov = torch.diag_embed(variance)
        mvn = MultivariateNormal(mean, cov)
        super().__init__(mvn)

    def rsample(self, sample_shape: torch.Size = torch.Size()):
        samples = super().rsample(sample_shape=sample_shape)
        if samples.dim() >= 1 and samples.shape[-1] == 1:
            samples = samples.squeeze(-1)
        return samples


class DeterministicHead(SurrogateModel, nn.Module):
    """MLP backbone + deterministic linear head (no Bayesian inference).

    This is a drop-in replacement for VBLL in ablation experiments. It uses
    the same backbone architecture but replaces the Bayesian last layer with
    a simple ``nn.Linear``. Predictions return near-zero variance.

    When ``num_layers=0``, the backbone is ``nn.Identity()`` and the head is
    a single ``nn.Linear`` — a truly linear model.

    Args:
        train_x: Training inputs [N, D]
        train_y: Training targets [N, 1]
        hidden_features: Hidden units per layer (default: 64)
        num_layers: Number of hidden layers (default: 3). 0 gives a linear model.
        activation: 'elu', 'relu', 'tanh', 'gelu' (default: 'elu')
        standardize: Standardize targets (default: True)
        num_epochs: Max training epochs (default: 10000)
        patience: Early stopping patience (default: 100)
        batch_size: Mini-batch size (default: 32)
        lr: Learning rate (default: 3e-4)
        wd: Weight decay (default: 1e-3)
        clip_val: Gradient clipping value (default: 1.0)
        device: 'cuda' or 'cpu' (default: auto)
    """

    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        hidden_features: int = 64,
        num_layers: int = 3,
        activation: str = "elu",
        standardize: bool = True,
        num_epochs: int = 10000,
        patience: Union[int, bool] = 100,
        batch_size: int = 32,
        lr: float = 3e-4,
        wd: float = 1e-3,
        clip_val: float = 1.0,
        device: Optional[str] = None,
        reinitialize_each_iteration: bool = True,
        refit_epochs: Optional[int] = None,
    ):
        nn.Module.__init__(self)
        self._reinitialize_each_iteration = reinitialize_each_iteration

        self.train_x = train_x if train_x is None else self._to_tensor(train_x)
        self.train_y = train_y if train_y is None else self._to_tensor(train_y)

        if self.train_y is not None and self.train_y.ndim == 1:
            self.train_y = self.train_y.unsqueeze(-1)

        self.in_features = self.train_x.shape[-1] if train_x is not None else None
        self.out_features = self.train_y.shape[-1] if train_y is not None else 1

        self.hidden_features = hidden_features
        self.num_layers = num_layers
        self.activation_name = activation
        self.standardize = standardize
        self._y_mean = None
        self._y_std = None
        # Optional reduced epoch budget for in-round refits during qlogei batch
        # acquisition. When set, the second and later fit() calls cap num_epochs
        # at this value. The first fit() always uses the full num_epochs.
        self.refit_epochs = refit_epochs
        self._has_been_fit = False

        self.num_epochs = num_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.wd = wd
        self.clip_val = clip_val

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.in_features is not None:
            self._build_network()
            self.to(self.device)

    @staticmethod
    def _to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float()
        return x.float()

    def _build_network(self):
        activation_map = {
            "elu": nn.ELU(),
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
        }
        act = activation_map.get(self.activation_name, nn.ELU())

        if self.num_layers == 0:
            self.backbone = nn.Identity()
            self.head = nn.Linear(self.in_features, self.out_features)
        else:
            layers = [nn.Linear(self.in_features, self.hidden_features), act]
            for _ in range(self.num_layers - 1):
                layers.append(nn.Sequential(nn.Linear(self.hidden_features, self.hidden_features), act))
            self.backbone = nn.Sequential(*layers)
            self.head = nn.Linear(self.hidden_features, self.out_features)

    def forward(self, x: torch.Tensor):
        x = x.to(self.device)
        features = self._backbone_inference(x)
        return self.head(features)

    def _get_param_groups(self) -> list:
        """Get parameter groups for optimizer."""
        return [{"params": self.parameters(), "weight_decay": self.wd}]

    def fit(self):
        if self.train_x is None or self.train_y is None:
            raise ValueError("Cannot fit model without training data.")

        X_train = self.train_x.to(self.device)
        Y_train = self.train_y.to(self.device)

        if self.standardize:
            self._y_mean = Y_train.mean(dim=0, keepdim=True)
            self._y_std = Y_train.std(dim=0, keepdim=True).clamp(min=1e-6)
            Y_train = (Y_train - self._y_mean) / self._y_std

        dataset = torch.utils.data.TensorDataset(X_train, Y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self._get_param_groups(), lr=self.lr)
        use_amp = hasattr(self, 'backbone') and hasattr(self.backbone, 'amp') and self.backbone.amp
        scaler = GradScaler('cuda', enabled=use_amp) if torch.cuda.is_available() else None

        best_loss = float("inf")
        best_state_buf = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        best_state_valid = False
        patience_counter = 0
        self.train()
        epoch_budget = (
            self.refit_epochs if (self.refit_epochs is not None and self._has_been_fit)
            else self.num_epochs
        )
        final_epoch = epoch_budget
        early_stopped = False

        for epoch in range(epoch_budget):
            epoch_losses = []
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                preds = self(batch_x)
                loss = torch.nn.functional.mse_loss(preds, batch_y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                    optimizer.step()
                optimizer.zero_grad()
                epoch_losses.append(loss.item())

            avg_loss = np.mean(epoch_losses)
            if avg_loss < best_loss:
                best_loss = avg_loss
                for k, v in self.state_dict().items():
                    if k in best_state_buf:
                        best_state_buf[k].copy_(v, non_blocking=True)
                    else:
                        best_state_buf[k] = v.detach().cpu().clone()
                best_state_valid = True
                patience_counter = 0
            else:
                patience_counter += 1

            if self.patience is not False and patience_counter >= self.patience:
                final_epoch = epoch + 1
                early_stopped = True
                break

        self._last_fit_stats = {
            "epochs": final_epoch,
            "max_epochs": epoch_budget,
            "early_stopped": early_stopped,
            "best_loss": best_loss,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": self.batch_size,
        }

        if best_state_valid:
            self.load_state_dict({k: v.to(self.device) for k, v in best_state_buf.items()})
        del optimizer, scaler
        self.eval()
        self._has_been_fit = True

    def _unstandardize(self, mean):
        if self.standardize and self._y_mean is not None:
            return mean * self._y_std.to(mean.device) + self._y_mean.to(mean.device)
        return mean

    def predict(self, x, observation_noise=True, return_var=True, return_posterior=False):
        self.eval()
        x = x.to(self.device)

        with torch.no_grad():
            raw = self.head(self._backbone_inference(x))
            mean = self._unstandardize(raw)
            # Deterministic head: near-zero variance
            variance = torch.full_like(mean, 1e-6)

        if return_posterior:
            return DeterministicPosterior(mean.squeeze(-1), variance.squeeze(-1))
        elif return_var:
            return mean, variance
        else:
            return mean

    def posterior(self, X, observation_noise=False, posterior_transform=None, **kwargs):
        if X.ndim == 3:
            X = X.squeeze(-2)
        return self.predict(X, observation_noise=observation_noise, return_posterior=True)

    def _supports_warm_start(self):
        return True

    def update_data(self, train_x, train_y):
        self.train_x = self._to_tensor(train_x)
        self.train_y = self._to_tensor(train_y)
        if self.train_y.ndim == 1:
            self.train_y = self.train_y.unsqueeze(-1)
        self.fit()
        return True
