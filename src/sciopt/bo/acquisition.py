"""Acquisition functions used by the paper simulations."""

from typing import Optional

from botorch.acquisition import AcquisitionFunction
from botorch.models.model import Model
from torch import Tensor


class _DummyModel(Model):
    """Minimal model used while parsing acquisition configuration."""

    @property
    def num_outputs(self) -> int:
        return 1

    def posterior(self, X: Tensor, **kwargs):
        raise NotImplementedError("Dummy model is only used for configuration")


class ThompsonSampling(AcquisitionFunction):
    """Signal the optimizer to use the surrogate's Thompson-sampling path."""

    def __init__(
        self,
        model: Optional[Model] = None,
        maximize: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(model=model if model is not None else _DummyModel())
        self._maximize = maximize

    @property
    def maximize(self) -> bool:
        return self._maximize

    def forward(self, X: Tensor) -> Tensor:
        raise NotImplementedError(
            "ThompsonSampling does not support direct evaluation; "
            "the optimizer uses its dedicated batch path"
        )

    def __repr__(self) -> str:
        return f"ThompsonSampling(maximize={self._maximize})"


class ArgMax(AcquisitionFunction):
    """Greedy acquisition that ranks candidates by surrogate predictions."""

    def __init__(
        self,
        model: Optional[Model] = None,
        maximize: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(model=model if model is not None else _DummyModel())
        self._maximize = maximize

    @property
    def maximize(self) -> bool:
        return self._maximize

    def forward(self, X: Tensor) -> Tensor:
        if X.dim() == 3:
            X = X.squeeze(-2)
        predictions = self.model.predict(X, return_var=False)
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        if predictions.dim() > 1 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
        return predictions if self._maximize else -predictions

    def __repr__(self) -> str:
        return f"ArgMax(maximize={self._maximize})"
