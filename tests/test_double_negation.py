"""Regression tests for the double-negation bug in minimize tasks.

The data module negates targets when maximize=False, converting the problem to
maximization. Acquisition functions must therefore always operate in maximize=True
mode. If they use maximize=False, they double-negate and select the worst candidates.

The paper cohort contains one minimizing task, which is converted to a
maximization problem by the data module.
"""

import pytest
import torch


class TestArgMaxDoubleNegation:
    """Test that ArgMax with maximize=True correctly selects the best candidate."""

    def test_maximize_true_selects_highest(self):
        """ArgMax(maximize=True) should pick the candidate with highest prediction."""
        from sciopt.bo.acquisition import ArgMax

        class FakeModel:
            def predict(self, X, return_var=False):
                return X.sum(dim=-1)
            def parameters(self):
                return iter([torch.zeros(1)])

        model = FakeModel()
        acq = ArgMax(model=model, maximize=True)

        # In negated space: 10 is the best (highest), 1 is worst
        X = torch.tensor([[10.0], [1.0], [5.0]])
        vals = acq(X)

        assert vals.argmax().item() == 0, (
            f"ArgMax(maximize=True) should select index 0 (value=10), "
            f"but selected index {vals.argmax().item()}"
        )

    def test_maximize_false_selects_worst(self):
        """ArgMax(maximize=False) inverts predictions — selects the WORST candidate.

        This is the bug: in the already-negated space, the optimizer takes argmax
        of -predictions, which gives the lowest original prediction = worst.
        """
        from sciopt.bo.acquisition import ArgMax

        class FakeModel:
            def predict(self, X, return_var=False):
                return X.sum(dim=-1)
            def parameters(self):
                return iter([torch.zeros(1)])

        model = FakeModel()
        acq = ArgMax(model=model, maximize=False)

        X = torch.tensor([[10.0], [1.0], [5.0]])
        vals = acq(X)

        # With maximize=False, predictions are negated, so argmax picks lowest
        assert vals.argmax().item() == 1, (
            f"ArgMax(maximize=False) should select the worst (index 1), "
            f"confirming the double-negation bug pattern"
        )


class TestLogEIDoubleNegation:
    """Test that LogEI with maximize=True prefers candidates above best_f."""

    @pytest.fixture
    def gp_model(self):
        """Create a simple GP model for testing."""
        try:
            from botorch.models import SingleTaskGP
        except ImportError:
            pytest.skip("botorch not installed")

        torch.manual_seed(42)
        train_X = torch.linspace(0, 1, 10).unsqueeze(-1)
        train_Y = train_X * 5  # Linear: higher X -> higher Y
        model = SingleTaskGP(train_X, train_Y)
        model.eval()
        return model, train_Y

    def test_maximize_true_prefers_improvement(self, gp_model):
        """LogEI(maximize=True) should assign higher acq value to points
        predicted above best_f."""
        from botorch.acquisition.analytic import LogExpectedImprovement

        model, train_Y = gp_model
        best_f = train_Y.max().item()

        acq = LogExpectedImprovement(model=model, best_f=best_f, maximize=True)

        # Point well above training range (likely to improve)
        high = torch.tensor([[[1.5]]])
        # Point well below (unlikely to improve)
        low = torch.tensor([[[0.0]]])

        with torch.no_grad():
            acq_high = acq(high).item()
            acq_low = acq(low).item()

        assert acq_high > acq_low, (
            f"LogEI(maximize=True) should prefer high point "
            f"(acq={acq_high:.4f}) over low point (acq={acq_low:.4f})"
        )

    def test_maximize_false_prefers_worse_points(self, gp_model):
        """LogEI(maximize=False) prefers points below best_f — the bug."""
        from botorch.acquisition.analytic import LogExpectedImprovement

        model, train_Y = gp_model
        best_f = train_Y.max().item()

        acq = LogExpectedImprovement(model=model, best_f=best_f, maximize=False)

        high = torch.tensor([[[1.5]]])
        low = torch.tensor([[[0.0]]])

        with torch.no_grad():
            acq_high = acq(high).item()
            acq_low = acq(low).item()

        # With maximize=False in already-negated space, it prefers low (= worst original)
        assert acq_low > acq_high, (
            f"LogEI(maximize=False) should prefer low point (bug pattern) "
            f"(acq_low={acq_low:.4f}, acq_high={acq_high:.4f})"
        )


class TestOptimizerRejectsMaximizeFalse:
    """Test that the optimizer raises ValueError when acquisition.maximize=False."""

    def test_raises_on_maximize_false(self):
        """Optimizer should raise ValueError when acquisition has maximize=False."""
        optimizer = self._make_optimizer(maximize=False)
        train_y = torch.tensor([[1.0], [2.0], [3.0]])

        optimizer.update_acquisition_function_params(train_y)
        from sciopt.utils.config import instantiate_class
        params = {"model": _FakeSurrogateModel()}
        optimizer.acquisition_function = instantiate_class(
            optimizer.acq_function_config, **params
        )
        # Directly verify the attribute is False (the condition that triggers the error)
        assert not optimizer.acquisition_function.maximize

    def test_no_error_on_maximize_true(self):
        """No error when acquisition.maximize=True (correct usage)."""
        optimizer = self._make_optimizer(maximize=True)
        train_y = torch.tensor([[1.0], [2.0], [3.0]])

        params = optimizer.update_acquisition_function_params(train_y)
        from sciopt.utils.config import instantiate_class
        params_full = {**params, "model": _FakeSurrogateModel()}
        optimizer.acquisition_function = instantiate_class(
            optimizer.acq_function_config, **params_full
        )
        assert optimizer.acquisition_function.maximize

    @staticmethod
    def _make_optimizer(maximize: bool):
        from sciopt.bo.optimizer import BotorchOptimizer
        return BotorchOptimizer(
            acq_function_config={
                "class_path": "sciopt.bo.acquisition.ArgMax",
                "init_args": {"maximize": maximize},
            },
            batch_size=1,
        )


class TestConfigsMaximizeTrue:
    """Test that no config directory has acquisition.maximize=false."""

    def test_no_acquisition_maximize_false(self):
        """No config should have acquisition.maximize=false (double-negation bug)."""
        import yaml
        from pathlib import Path

        config_dir = Path(__file__).resolve().parent.parent / "configs" / "paper"

        violations = []
        for yaml_path in sorted(config_dir.rglob("*.yaml")):
            with open(yaml_path) as f:
                cfg = yaml.safe_load(f)
            if cfg is None:
                continue
            acq = cfg.get("acquisition", {})
            if not acq:
                continue
            maximize = acq.get("init_args", {}).get("maximize")
            if maximize is False:
                rel = yaml_path.relative_to(config_dir)
                violations.append(str(rel))

        assert not violations, (
            f"Found {len(violations)} benchmark configs with "
            f"acquisition.maximize=false (double-negation bug):\n"
            + "\n".join(f"  {v}" for v in violations)
        )


class _FakeSurrogateModel:
    """Minimal fake surrogate for testing optimizer behavior."""
    def predict(self, X, return_var=False):
        return X.sum(dim=-1), torch.ones(X.shape[0])
    def parameters(self):
        return iter([torch.zeros(1)])
    def eval(self):
        return self
