"""Tests for the reported linear and MLP greedy surrogates."""

import torch

from sciopt.surrogate_models.deterministic import (
    DeterministicHead,
    DeterministicPosterior,
)


def test_deterministic_linear_and_mlp_fit_predict(synthetic_train_data):
    x, y = synthetic_train_data
    for layers in (0, 1):
        model = DeterministicHead(
            train_x=x,
            train_y=y,
            hidden_features=16,
            num_layers=layers,
            num_epochs=5,
            patience=False,
            batch_size=16,
            device="cpu",
        )
        model.fit()
        mean, variance = model.predict(x[:5])
        assert mean.shape == variance.shape == (5, 1)
        assert torch.isfinite(mean).all()
        assert isinstance(model.posterior(x[:5]), DeterministicPosterior)
