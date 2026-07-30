"""Tests for the reported Gaussian-process surrogate."""

import torch

from sciopt.surrogate_models.gp import GP, SurrogateModel


def test_surrogate_model_defaults_to_cold_start():
    class Dummy(SurrogateModel):
        def fit(self):
            return None

        def predict(self, X_test):
            return X_test

    assert Dummy().supports_incremental_update() is False


def test_gp_fit_predict_and_posterior(small_dataset):
    x, y = small_dataset
    model = GP(train_x=x, train_y=y)
    model.fit()
    mean, variance = model.predict(x[:3])
    assert mean.shape[0] == 3
    assert variance.shape[0] == 3
    assert torch.isfinite(mean).all()
    assert hasattr(model.posterior(x[:3]), "variance")
    assert model.update_data(x, y) is False
