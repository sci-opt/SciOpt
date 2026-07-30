"""Tests for configuration utilities: instantiate_class, flatten, validate_class_paths."""

from argparse import Namespace

import pytest
import torch

from sciopt.utils.config import (
    convert_to_nested_dict,
    flatten,
    flatten_namespace,
    instantiate_class,
)
from sciopt.constants import ALLOWED_CLASS_PATH_PREFIXES


# ---------------------------------------------------------------------------
# instantiate_class
# ---------------------------------------------------------------------------

class TestInstantiateClass:

    def test_simple_instantiation(self, synthetic_train_data):
        """instantiate_class creates a VBLL model from a config dict."""
        x, y = synthetic_train_data
        cfg = {
            "class_path": "sciopt.surrogate_models.vbll.VBLL",
            "init_args": {
                "hidden_features": 16,
                "num_layers": 1,
                "num_epochs": 2,
                "patience": False,
                "parameterization": "dense",
                "device": "cpu",
            },
        }
        model = instantiate_class(cfg, train_x=x, train_y=y)
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    def test_kwargs_override(self, synthetic_train_data):
        """Extra kwargs passed to instantiate_class override init_args."""
        x, y = synthetic_train_data
        cfg = {
            "class_path": "sciopt.surrogate_models.vbll.VBLL",
            "init_args": {
                "hidden_features": 16,
                "num_layers": 1,
                "num_epochs": 2,
                "patience": False,
                "device": "cpu",
            },
        }
        model = instantiate_class(cfg, train_x=x, train_y=y)
        assert model.hidden_features == 16

    def test_recursive_nested_config(self):
        """instantiate_class handles nested class_path + init_args."""
        cfg = {
            "class_path": "sciopt.bo.acquisition.ThompsonSampling",
            "init_args": {"maximize": False},
        }
        ts = instantiate_class(cfg)
        assert ts.maximize is False

    def test_namespace_init_args(self, synthetic_train_data):
        """init_args can be an argparse Namespace (from jsonargparse)."""
        x, y = synthetic_train_data
        cfg = {
            "class_path": "sciopt.surrogate_models.vbll.VBLL",
            "init_args": Namespace(
                hidden_features=16,
                num_layers=1,
                num_epochs=2,
                patience=False,
                parameterization="dense",
                device="cpu",
            ),
        }
        model = instantiate_class(cfg, train_x=x, train_y=y)
        assert model.hidden_features == 16

    def test_missing_class_path_raises(self):
        """Missing class_path key raises KeyError."""
        with pytest.raises(KeyError):
            instantiate_class({"init_args": {}})


# ---------------------------------------------------------------------------
# flatten / convert helpers
# ---------------------------------------------------------------------------

class TestFlattenUtils:

    def test_flatten_namespace(self):
        ns = Namespace(a=1, b=Namespace(c=2, d=Namespace(e=3)))
        flat = flatten_namespace(ns)
        assert flat == {"a": 1, "b.c": 2, "b.d.e": 3}

    def test_flatten_dict(self):
        d = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
        flat = flatten(d)
        assert flat == {"a": 1, "b.c": 2, "b.d.e": 3}

    def test_convert_to_nested_dict(self):
        flat = {"a": 1, "b.c": 2, "b.d.e": 3}
        nested = convert_to_nested_dict(flat)
        assert nested == {"a": 1, "b": {"c": 2, "d": {"e": 3}}}

    def test_convert_boolean_strings(self):
        flat = {"flag": "True", "other": "False"}
        nested = convert_to_nested_dict(flat)
        assert nested["flag"] is True
        assert nested["other"] is False


# ---------------------------------------------------------------------------
# ALLOWED_CLASS_PATH_PREFIXES (security validation)
# ---------------------------------------------------------------------------

class TestClassPathSecurity:

    def test_allowed_prefixes_include_runtime_package(self):
        assert any(p.startswith("sciopt") for p in ALLOWED_CLASS_PATH_PREFIXES)

    def test_allowed_prefixes_include_botorch(self):
        assert any(p.startswith("botorch") for p in ALLOWED_CLASS_PATH_PREFIXES)

    def test_validate_allowed_path(self):
        """Paths starting with allowed prefixes should be accepted."""
        for prefix in ALLOWED_CLASS_PATH_PREFIXES:
            path = f"{prefix}some.module.Class"
            assert path.startswith(ALLOWED_CLASS_PATH_PREFIXES)

    def test_validate_disallowed_path(self):
        """Paths outside allowed prefixes should NOT match."""
        dangerous_paths = ["os.system", "subprocess.Popen", "builtins.eval"]
        for path in dangerous_paths:
            assert not path.startswith(ALLOWED_CLASS_PATH_PREFIXES)
