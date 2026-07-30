"""Tests for the reported MLP-ensemble surrogate."""

import torch

from sciopt.surrogate_models.ensemble import Ensemble, EnsemblePosterior


def test_ensemble_fit_predict_posterior_and_thompson(synthetic_train_data):
    x, y = synthetic_train_data
    model = Ensemble(
        train_x=x,
        train_y=y,
        n_members=3,
        hidden_features=16,
        num_layers=1,
        num_epochs=5,
        patience=False,
        batch_size=16,
        device="cpu",
    )
    model.fit()
    mean, variance = model.predict(x[:5])
    assert mean.shape == variance.shape == (5, 1)
    assert torch.isfinite(mean).all()
    assert (variance > 0).all()
    assert isinstance(model.posterior(x[:5]), EnsemblePosterior)
    assert model.thompson_sample(x[:5], n_samples=3).shape == (3, 5)
