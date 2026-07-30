"""Shared fixtures for the simulation test suite."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch


# Force CPU for all tests (no GPU dependency)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def device():
    """Return CPU device for testing."""
    return torch.device("cpu")


@pytest.fixture
def synthetic_train_data():
    """Small synthetic regression dataset (50 samples, 10 features)."""
    torch.manual_seed(42)
    x = torch.randn(50, 10)
    y = (x[:, 0] * 2 + x[:, 1] - 0.5 * x[:, 2]).unsqueeze(-1) + torch.randn(50, 1) * 0.1
    return x, y


@pytest.fixture
def synthetic_test_data():
    """Small synthetic test dataset (20 samples, 10 features)."""
    torch.manual_seed(123)
    x = torch.randn(20, 10)
    y = (x[:, 0] * 2 + x[:, 1] - 0.5 * x[:, 2]).unsqueeze(-1)
    return x, y


@pytest.fixture
def small_dataset():
    """Very small dataset for fast tests (10 samples, 5 features)."""
    torch.manual_seed(0)
    x = torch.randn(10, 5)
    y = x[:, 0:1] + torch.randn(10, 1) * 0.1
    return x, y


@pytest.fixture
def csv_dataset(tmp_path):
    """Create a temporary CSV file with numeric data for BaseDataModule tests."""
    n = 30
    np.random.seed(42)
    df = pd.DataFrame({
        "feat_0": np.random.randn(n),
        "feat_1": np.random.randn(n),
        "feat_2": np.random.randn(n),
        "target": np.random.randn(n),
    })
    path = tmp_path / "test_data.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def vbll_config():
    """Minimal VBLL config dict for instantiate_class tests."""
    return {
        "class_path": "sciopt.surrogate_models.vbll.VBLL",
        "init_args": {
            "hidden_features": 16,
            "num_layers": 1,
            "num_epochs": 5,
            "patience": False,
            "parameterization": "dense",
            "batch_size": 16,
        },
    }
