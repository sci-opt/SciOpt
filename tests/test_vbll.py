"""Tests for the reported variational Bayesian last-layer surrogate."""

import torch

from sciopt.surrogate_models.vbll import VBLL, VBLLPosterior


def _model(x, y):
    return VBLL(
        train_x=x,
        train_y=y,
        hidden_features=16,
        num_layers=1,
        num_epochs=5,
        patience=False,
        batch_size=16,
        device="cpu",
    )


def test_vbll_fit_predict_posterior_and_thompson(synthetic_train_data):
    x, y = synthetic_train_data
    model = _model(x, y)
    model.fit()
    mean, variance = model.predict(x[:5])
    assert mean.shape == variance.shape == (5, 1)
    assert torch.isfinite(mean).all()
    assert (variance > 0).all()
    assert isinstance(model.posterior(x[:5]), VBLLPosterior)
    assert model.thompson_sample(x[:5], n_samples=3).shape == (3, 5)
