"""Random-forest surrogate used by the reported simulations.

Wraps sklearn RandomForestRegressor with the SurrogateModel interface.
Uses the selected cached foundation-model embeddings as input features.
Uncertainty is estimated via tree variance (standard deviation across trees).
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch

from botorch.posteriors import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal

from sciopt.surrogate_models.gp import SurrogateModel


class RFPosterior(GPyTorchPosterior):
    """Wrap RF mean/variance into a BoTorch-compatible posterior."""

    def __init__(self, mean: torch.Tensor, variance: torch.Tensor):
        # Use batched 1×1 covariance (trivial Cholesky) instead of [N,N] diagonal
        # to avoid cusolver failures on large batches. covariance_matrix (not
        # scale_tril) for Pyro compatibility.
        cov = variance.clamp(min=1e-6).unsqueeze(-1).unsqueeze(-1)  # [N, 1, 1]
        mvn = MultivariateNormal(
            mean.unsqueeze(-1),       # [N, 1]
            covariance_matrix=cov,    # [N, 1, 1]
        )
        super().__init__(mvn)

    def rsample(self, sample_shape: torch.Size = torch.Size()):
        samples = super().rsample(sample_shape=sample_shape)
        if samples.dim() >= 1 and samples.shape[-1] == 1:
            samples = samples.squeeze(-1)
        return samples


class RFSurrogate(SurrogateModel):
    """Random Forest surrogate wrapping sklearn.

    Fits a RandomForestRegressor on cached embeddings and estimates
    uncertainty from tree disagreement.

    Args:
        train_x: Training inputs [N, D] (precomputed embeddings)
        train_y: Training targets [N, 1]
        n_estimators: Number of trees (default: 100)
        max_depth: Maximum tree depth (default: None = unlimited)
        min_samples_leaf: Minimum samples per leaf (default: 1)
        criterion: Split quality criterion (default: 'friedman_mse')
        max_features: Features per split (default: 1.0 = all features)
        standardize: Standardize targets (default: False)
        random_state: Random seed for RF (default: 42)
    """

    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 1,
        criterion: str = "friedman_mse",
        max_features: Union[str, float] = 1.0,
        standardize: bool = False,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.standardize = standardize
        self.random_state = random_state

        self._y_mean = 0.0
        self._y_std = 1.0
        self.rf = None

        self.train_x = self._to_numpy(train_x) if train_x is not None else None
        self.train_y = self._to_numpy(train_y) if train_y is not None else None

    @staticmethod
    def _to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def fit(self):
        from sklearn.ensemble import RandomForestRegressor

        if self.train_x is None or self.train_y is None:
            raise ValueError("Cannot fit without training data.")

        X = self.train_x
        y = self.train_y.ravel()

        if self.standardize:
            self._y_mean = float(np.mean(y))
            self._y_std = float(max(np.std(y), 1e-6))
            y = (y - self._y_mean) / self._y_std

        self.rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.rf.fit(X, y)

        self._last_fit_stats = {
            "epochs": 1,
            "max_epochs": 1,
            "early_stopped": False,
            "best_loss": 0.0,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": len(X),
        }

    def predict(self, x, observation_noise=True, return_var=True, return_posterior=False):
        if self.rf is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = self._to_numpy(x)

        # Get predictions from each tree for uncertainty
        tree_preds = np.array([tree.predict(X) for tree in self.rf.estimators_])

        mean_std = tree_preds.mean(axis=0)
        var_std = tree_preds.var(axis=0)

        # Unstandardize
        mean = mean_std * self._y_std + self._y_mean
        var = var_std * (self._y_std ** 2)
        var = np.maximum(var, 1e-6)

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        mean_t = torch.from_numpy(mean).float().unsqueeze(-1).to(device)
        var_t = torch.from_numpy(var).float().unsqueeze(-1).to(device)

        if return_posterior:
            return RFPosterior(mean_t.squeeze(-1), var_t.squeeze(-1))
        elif return_var:
            return mean_t, var_t
        else:
            return mean_t

    @property
    def num_outputs(self) -> int:
        """BoTorch-compatible: number of outputs per data point."""
        return 1

    def posterior(self, X, observation_noise=False, posterior_transform=None, **kwargs):
        if X.ndim == 3:
            X = X.squeeze(-2)
        return self.predict(X, observation_noise=observation_noise, return_posterior=True)

    def supports_incremental_update(self) -> bool:
        return False

    def update_data(self, train_x, train_y) -> bool:
        self.train_x = self._to_numpy(train_x)
        self.train_y = self._to_numpy(train_y)
        return False
