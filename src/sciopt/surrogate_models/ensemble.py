"""Ensemble surrogate models for Bayesian Optimization.

Provides M independent MLP heads on pre-computed foundation-model embeddings.

Uncertainty comes from head disagreement (law of total variance).
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn

from botorch.posteriors import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DiagLinearOperator

from sciopt.surrogate_models.gp import SurrogateModel
class EnsemblePosterior(GPyTorchPosterior):
    """Wrap ensemble mean/variance into a BoTorch-compatible posterior.

    Uses batch semantics (N independent 1D Gaussians) instead of a single
    N-dimensional joint Gaussian. This avoids allocating an [N, N] covariance
    matrix when only the diagonal is ever used (e.g. by LogEI).
    """

    def __init__(self, mean: torch.Tensor, variance: torch.Tensor):
        # mean: [N], variance: [N] → batch of N independent 1D Gaussians
        # Use DiagLinearOperator so gpytorch takes the lazy path (no Cholesky).
        # Passing a raw tensor triggers cusolver Cholesky which segfaults on
        # ill-conditioned batched matrices when ensemble heads nearly agree.
        var_clamped = variance.clamp(min=1e-6).unsqueeze(-1)  # [N, 1]
        mvn = MultivariateNormal(
            mean.unsqueeze(-1),               # [N, 1]
            DiagLinearOperator(var_clamped),   # lazy [N, 1, 1] — no Cholesky
        )
        super().__init__(mvn)

    def rsample(self, sample_shape: torch.Size = torch.Size()):
        samples = super().rsample(sample_shape=sample_shape)
        if samples.dim() >= 1 and samples.shape[-1] == 1:
            samples = samples.squeeze(-1)
        return samples


class Ensemble(SurrogateModel, nn.Module):
    """Ensemble of M independent MLP heads on pre-computed embeddings.

    Takes pre-computed embedding vectors as input (no FM backbone).
    Each head is independently initialized for diversity. Uncertainty
    comes from head disagreement.

    Args:
        train_x: Training inputs [N, D] (pre-computed embeddings)
        train_y: Training targets [N, 1]
        n_members: Number of ensemble heads (default: 5)
        hidden_features: MLP hidden dim (default: 64)
        num_layers: Number of MLP hidden layers (default: 0 = linear)
        activation: 'elu', 'relu', 'tanh', 'gelu' (default: 'elu')
        standardize: Standardize targets (default: True)
        normalize: Normalize inputs (default: False)
        num_epochs: Max training epochs (default: 3000)
        patience: Early stopping patience (default: 100)
        batch_size: Mini-batch size (default: 8)
        lr: Learning rate (default: 3e-4)
        wd: Weight decay (default: 1e-3)
        clip_val: Gradient clipping value (default: 1.0)
        device: 'cuda' or 'cpu' (default: auto)
    """

    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        n_members: int = 5,
        hidden_features: int = 64,
        num_layers: int = 0,
        activation: str = "elu",
        standardize: bool = True,
        normalize: bool = False,
        num_epochs: int = 3000,
        patience: Union[int, bool] = 100,
        batch_size: int = 8,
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

        self.n_members = n_members
        self.hidden_features = hidden_features
        self.num_layers = num_layers
        self.activation_name = activation
        self.standardize = standardize
        self.normalize = normalize
        self.num_epochs = num_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.wd = wd
        self.clip_val = clip_val
        # Optional reduced epoch budget for in-round refits during qlogei batch
        # acquisition. When set, the second and later fit() calls cap num_epochs
        # at this value. The first fit() always uses the full num_epochs.
        self.refit_epochs = refit_epochs
        self._has_been_fit = False

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.in_features = self.train_x.shape[-1] if train_x is not None else None
        if self.in_features is not None:
            self._build_heads()
            self.to(self.device)

        self._initialized = False

    @staticmethod
    def _to_tensor(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float()
        return x.float()

    def _build_heads(self):
        """Build M independent MLP heads."""
        activation_map = {
            "elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU,
        }
        act_cls = activation_map.get(self.activation_name, nn.ELU)

        heads = []
        for _ in range(self.n_members):
            if self.num_layers == 0:
                heads.append(nn.Sequential(nn.Linear(self.in_features, 1)))
            else:
                layers = [nn.Linear(self.in_features, self.hidden_features), act_cls()]
                for _ in range(self.num_layers - 1):
                    layers.extend([nn.Linear(self.hidden_features, self.hidden_features), act_cls()])
                layers.append(nn.Linear(self.hidden_features, 1))
                heads.append(nn.Sequential(*layers))
        self.heads = nn.ModuleList(heads)

    def _initialize_heads(self):
        """Initialize each head with a different seed for diversity."""
        rng_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

        for i in range(self.n_members):
            torch.manual_seed(i * 1337)
            for module in self.heads[i].modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        torch.random.set_rng_state(rng_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)

    @property
    def num_outputs(self) -> int:
        return 1

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = x.to(self.device)
        if self.normalize:
            x = self._normalize_inputs(x)
        return [self.heads[k](x) for k in range(self.n_members)]

    def fit(self):
        if self.train_x is None or self.train_y is None:
            raise ValueError("Cannot fit model without training data.")

        if not self._initialized:
            self._initialize_heads()
            self._initialized = True

        X_train = self.train_x.to(self.device)
        Y_train = self.train_y.to(self.device)

        if self.standardize:
            Y_train = self._standardize_targets(Y_train)

        if self.normalize:
            self._compute_input_stats(X_train)

        dataset = torch.utils.data.TensorDataset(X_train, Y_train)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.wd)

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
                if self.normalize:
                    batch_x = self._normalize_inputs(batch_x)

                loss = torch.tensor(0.0, device=self.device)
                for k in range(self.n_members):
                    preds = self.heads[k](batch_x)
                    loss = loss + nn.functional.mse_loss(preds, batch_y)

                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.clip_val)
                optimizer.step()
                optimizer.zero_grad()
                epoch_losses.append(loss.item() / self.n_members)

            avg_loss = np.mean(epoch_losses)
            if avg_loss < best_loss:
                best_loss = avg_loss
                for k, v in self.state_dict().items():
                    best_state_buf[k].copy_(v, non_blocking=True)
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
        }

        if best_state_valid:
            self.load_state_dict({k: v.to(self.device) for k, v in best_state_buf.items()})
        del optimizer
        self._has_been_fit = True

        self.eval()

    def _unstandardize(self, mean: torch.Tensor) -> torch.Tensor:
        if self.standardize:
            return self._unstandardize_mean(mean)
        return mean

    def predict(
        self,
        x: torch.Tensor,
        observation_noise: bool = True,
        return_var: bool = True,
        return_posterior: bool = False,
    ):
        self.eval()
        x = x.to(self.device)

        with torch.no_grad():
            if self.normalize:
                x = self._normalize_inputs(x)
            preds = torch.stack([self.heads[k](x) for k in range(self.n_members)])
            preds = torch.stack([self._unstandardize(p) for p in preds])

            ensemble_mean = preds.mean(dim=0)
            ensemble_var = preds.var(dim=0).clamp_min(1e-12)

        if return_posterior:
            return EnsemblePosterior(ensemble_mean.squeeze(-1), ensemble_var.squeeze(-1))
        elif return_var:
            return ensemble_mean, ensemble_var
        else:
            return ensemble_mean

    def posterior(
        self,
        X: torch.Tensor,
        observation_noise: bool = False,
        posterior_transform=None,
        **kwargs,
    ) -> EnsemblePosterior:
        if X.ndim == 3:
            X = X.squeeze(-2)
        return self.predict(X, observation_noise=observation_noise, return_posterior=True)

    def thompson_sample(self, x: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Draw function samples by randomly selecting ensemble members."""
        self.eval()
        x = x.to(self.device)

        with torch.no_grad():
            if self.normalize:
                x = self._normalize_inputs(x)
            results = []
            for _ in range(n_samples):
                k = torch.randint(0, self.n_members, (1,)).item()
                pred = self.heads[k](x)
                pred = self._unstandardize(pred)
                results.append(pred.squeeze(-1))
        return torch.stack(results)

    def thompson_sample_with_member(
        self,
        x: torch.Tensor,
        member_idx: int,
        noise_seed: int,
    ) -> torch.Tensor:
        """Deterministic Thompson sample for multi-GPU consistency."""
        self.eval()
        x = x.to(self.device)

        with torch.no_grad():
            if self.normalize:
                x = self._normalize_inputs(x)
            pred = self.heads[member_idx](x)
            pred = self._unstandardize(pred)
        return pred.squeeze(-1)

    def _supports_warm_start(self) -> bool:
        return True

    def update_data(self, train_x, train_y) -> bool:
        self.train_x = self._to_tensor(train_x)
        self.train_y = self._to_tensor(train_y)
        if self.train_y.ndim == 1:
            self.train_y = self.train_y.unsqueeze(-1)
        self.fit()
        return True
