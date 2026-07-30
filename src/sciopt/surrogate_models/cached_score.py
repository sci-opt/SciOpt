"""Zero-shot cached-score surrogate for precomputed FM log-likelihoods.

Pairs with `cached_parquet_embeddings` pointed at a scalar column (e.g. `pll`).
The surrogate is an identity pass-through: `predict(x) = x[:, 0:1]`, variance
is zero. No fit, no training, no GPU.

Semantics of the score column (named `pll` for historical reasons):
  * ESMC-600m / RNA-FM — wt_marginal pseudo-log-likelihood (masked LM).
  * ChemFM-1B / Evo2-1B base — ar_next_token autoregressive log-likelihood
    (causal LM; not a pseudo-LL because no masking is needed).
All four are per-token length-normalized log-scores (higher = more likely);
direction is consistent, which is all the argmax acquisition needs.
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch

from sciopt.surrogate_models.gp import SurrogateModel


class CachedScoreSurrogate(SurrogateModel):
    """Pass through a precomputed score column as the prediction.

    Expects `x` of shape `[N, 1]` (the featurizer is pointed at a scalar column).
    """

    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor, None] = None,
        train_y: Union[np.ndarray, torch.Tensor, None] = None,
    ):
        self.train_x = train_x
        self.train_y = train_y

    @staticmethod
    def _to_tensor(x):
        if isinstance(x, torch.Tensor):
            return x.detach()
        return torch.as_tensor(np.asarray(x))

    def fit(self):
        n = 0 if self.train_x is None else int(self._to_tensor(self.train_x).shape[0])
        self._last_fit_stats = {
            "epochs": 1,
            "max_epochs": 1,
            "early_stopped": False,
            "best_loss": 0.0,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": n,
            "train_n": n,
        }

    def predict(self, x, observation_noise=False, return_var=True, return_posterior=False):
        X = self._to_tensor(x)
        if X.ndim == 1:
            X = X.unsqueeze(-1)
        mean = X[..., 0:1].to(dtype=torch.float32)
        var = torch.zeros_like(mean)

        if return_posterior:
            from sciopt.surrogate_models.rf import RFPosterior
            return RFPosterior(mean.squeeze(-1), var.squeeze(-1).clamp(min=1e-12))
        if return_var:
            return mean, var
        return mean

    @property
    def num_outputs(self) -> int:
        return 1

    def posterior(self, X, observation_noise=False, posterior_transform=None, **kwargs):
        if X.ndim == 3:
            X = X.squeeze(-2)
        return self.predict(X, observation_noise=observation_noise, return_posterior=True)

    def supports_incremental_update(self) -> bool:
        return False

    def update_data(self, train_x, train_y) -> bool:
        self.train_x = train_x
        self.train_y = train_y
        return False
