# from __future__ import annotations
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.likelihoods.gaussian_likelihood import GaussianLikelihood
from torch.optim.lr_scheduler import StepLR

from botorch.optim.fit import fit_gpytorch_mll_torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP

from abc import ABC, abstractmethod
from torch import Tensor, nn
from gpytorch.means.mean import Mean
from gpytorch.module import Module

from typing import Optional, Union
import gc
import numpy as np
import torch
import gpytorch
import warnings


# Activation map for the trainable bottleneck before the kernel. Kept in sync
# with VBLL._build_network's map (vbll.py) so `gp_bottleneck` and `vbll` share
# the exact same Linear+Activation architecture for controlled comparisons.
_BOTTLENECK_ACTIVATIONS = {
    "elu":  nn.ELU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
}


def _build_bottleneck(
    in_features: int,
    bottleneck_dim: int,
    bottleneck_layers: int,
    bottleneck_activation: str,
) -> nn.Sequential:
    """Build the trainable Sequential(Linear, Activation, ...) projector.

    Mirrors VBLL._build_network: layer-1 is Linear(in_features → bottleneck_dim)
    + activation; layers 2..N are Linear(bottleneck_dim → bottleneck_dim) +
    activation. The bottleneck shape matches VBLL's
    `num_layers`/`hidden_features` so comparisons isolate the head.
    """
    if bottleneck_layers < 1:
        raise ValueError(
            f"bottleneck_layers must be >= 1, got {bottleneck_layers}"
        )
    act_cls = _BOTTLENECK_ACTIVATIONS.get(bottleneck_activation.lower())
    if act_cls is None:
        raise ValueError(
            f"Unknown bottleneck_activation {bottleneck_activation!r}; "
            f"expected one of {sorted(_BOTTLENECK_ACTIVATIONS)}."
        )
    layers: list[nn.Module] = [nn.Linear(in_features, bottleneck_dim), act_cls()]
    for _ in range(bottleneck_layers - 1):
        layers.append(nn.Linear(bottleneck_dim, bottleneck_dim))
        layers.append(act_cls())
    return nn.Sequential(*layers)


class SurrogateModel(ABC):
    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass
    
    def supports_incremental_update(self) -> bool:
        """Return True if model supports incremental updates without re-instantiation.

        Respects ``reinitialize_each_iteration`` config: when True (default),
        always returns False regardless of model capability.  Subclasses should
        override ``_supports_warm_start()`` to declare native warm-start support.
        """
        if getattr(self, '_reinitialize_each_iteration', True):
            return False
        return self._supports_warm_start()

    def _supports_warm_start(self) -> bool:
        """Override in subclasses that natively support warm-start."""
        return False
    
    # ------------------------------------------------------------------
    # Target standardization helpers
    # ------------------------------------------------------------------

    def _standardize_targets(self, y: torch.Tensor) -> torch.Tensor:
        """Compute mean/std from y, store them, and return standardized y."""
        self._y_mean = y.mean(dim=0, keepdim=True)
        self._y_std = y.std(dim=0, keepdim=True).clamp(min=1e-6)
        return (y - self._y_mean) / self._y_std

    def _unstandardize_mean(self, mean: torch.Tensor) -> torch.Tensor:
        """Reverse target standardization on mean predictions."""
        y_mean = getattr(self, '_y_mean', None)
        if y_mean is None:
            return mean
        return mean * self._y_std.to(mean.device) + y_mean.to(mean.device)

    def _unstandardize_variance(self, variance: torch.Tensor) -> torch.Tensor:
        """Reverse target standardization on variance predictions."""
        y_std = getattr(self, '_y_std', None)
        if y_std is None:
            return variance
        return variance * (y_std.to(variance.device) ** 2)

    # ------------------------------------------------------------------
    # Input normalization helpers
    # ------------------------------------------------------------------

    def _compute_input_stats(self, x: torch.Tensor) -> torch.Tensor:
        """Compute min/max from x, store them, and return min-max normalized x to [0,1]."""
        self._x_min = x.min(dim=0, keepdim=True).values
        self._x_max = x.max(dim=0, keepdim=True).values
        x_range = torch.clamp(self._x_max - self._x_min, min=1e-6)
        return (x - self._x_min) / x_range

    def _normalize_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize inputs to [0,1] using stored statistics."""
        x_min = getattr(self, '_x_min', None)
        if x_min is None:
            return x
        x_range = torch.clamp(self._x_max.to(x.device) - x_min.to(x.device), min=1e-6)
        return (x - x_min.to(x.device)) / x_range

    # ------------------------------------------------------------------
    # PCA dimensionality reduction helpers
    # ------------------------------------------------------------------
    #
    # Plain ARD Matérn GP with 1152 lengthscales over ~100 labeled points is
    # under-identified, and kernel
    # evaluation on a 1152-dim pool of 100k candidates OOMs. PCA on the full
    # (train ∪ heldout) pool reduces both problems without touching labels.
    #
    # The fitted PCA is stored as (mean, components) torch tensors for
    # efficient forward/predict-time projection. sklearn PCA does the fit
    # (CPU-side); components are moved to the tensor's device on apply.

    def _fit_pca(self, x: torch.Tensor) -> None:
        """Fit PCA on ``x`` and cache mean + components as torch tensors.

        Stores ``self._pca_mean`` (shape ``[D_in]``) and
        ``self._pca_components`` (shape ``[D_out, D_in]``). Becomes a no-op
        when ``pca_dim`` is None or the input dimension is already ``<= pca_dim``.
        """
        pca_dim = getattr(self, "pca_dim", None)
        if not pca_dim or x.shape[-1] <= pca_dim:
            self._pca_mean = None
            self._pca_components = None
            return
        from sklearn.decomposition import PCA
        x_flat = x.reshape(-1, x.shape[-1])
        x_np = x_flat.detach().cpu().to(torch.float32).numpy()
        # sklearn requires n_components <= min(n_samples, n_features).
        n_comp = int(min(pca_dim, x_np.shape[0] - 1, x_np.shape[1]))
        if n_comp <= 0:
            self._pca_mean = None
            self._pca_components = None
            return
        pca = PCA(n_components=n_comp, random_state=getattr(self, "pca_seed", 42))
        pca.fit(x_np)
        device, dtype = x.device, x.dtype
        self._pca_mean = torch.from_numpy(pca.mean_).to(device=device, dtype=dtype)
        self._pca_components = torch.from_numpy(pca.components_).to(
            device=device, dtype=dtype
        )

    def _apply_pca(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` into the fitted PCA subspace. Pass-through if not fit.

        When ``self._pca_bypass_in_forward`` is True (set during training's
        MLL/head loop when the cached train embeddings were projected once
        in fit()), also pass through — otherwise we'd double-project.
        """
        if getattr(self, "_pca_bypass_in_forward", False):
            return x
        comps = getattr(self, "_pca_components", None)
        if comps is None:
            return x
        mean = self._pca_mean.to(device=x.device, dtype=x.dtype)
        comps = comps.to(device=x.device, dtype=x.dtype)
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        y = (x_flat - mean) @ comps.T
        return y.reshape(*orig_shape[:-1], y.shape[-1])

    def _fit_transform_pool(
        self,
        train_emb: torch.Tensor,
        heldout_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fit PCA on ``concat(train, heldout)`` then project training embeddings.

        This is the canonical entry point from ``fit()``: unsupervised,
        label-free, uses the full pool for well-conditioned variance
        estimation even when the training set is tiny (~100 points).
        """
        pca_dim = getattr(self, "pca_dim", None)
        if not pca_dim or train_emb.shape[-1] <= pca_dim:
            return train_emb
        if heldout_emb is not None and heldout_emb.numel() > 0:
            pool = torch.cat([train_emb, heldout_emb.to(train_emb.device)], dim=0)
        else:
            pool = train_emb
        self._fit_pca(pool)
        return self._apply_pca(train_emb)

    def update_data(self, train_x, train_y) -> bool:
        """Update training data and optionally perform incremental update.

        Args:
            train_x: All training inputs [N, D]
            train_y: All training targets [N, 1]

        Returns:
            True if model is ready to use (incremental update performed),
            False if model needs re-instantiation and full training.
        """
        return False

    def _has_trainable_projector(self) -> bool:
        """Check if backbone has a non-identity projection layer.

        When freeze_backbone=True, the LLM is frozen but the projection layer
        should remain trainable so it can learn a task-adapted low-dim
        representation.
        """
        backbone = getattr(self, 'backbone', None) or getattr(self, 'finetuning_model', None)
        if backbone is None:
            return False
        projector = getattr(backbone, 'projector', None)
        if projector is None:
            return False
        return not isinstance(projector, torch.nn.Identity)

    def _freeze_backbone_for_training(self, X_train, batch_size: int = 32):
        """Freeze LLM weights and cache pre-projection embeddings.

        If the backbone has a trainable projector, caches LLM output
        (pre-projection) so the projector can be trained each step.
        Otherwise caches full backbone output (post-projection).

        Returns:
            (cached_features, trainable_projector) where trainable_projector
            is True if the projector should be applied during training.
        """
        backbone = getattr(self, 'backbone', None) or getattr(self, 'finetuning_model', None)
        trainable_projector = self._has_trainable_projector()

        if trainable_projector:
            # Freeze LLM only, keep projector trainable
            backbone.llm.requires_grad_(False)
            backbone.projector.requires_grad_(True)
            # Cache LLM outputs (pre-projection, e.g. 1152-dim)
            extract_fn = backbone.get_embeddings
        else:
            # Freeze everything, cache full output
            backbone.requires_grad_(False)
            extract_fn = backbone

        with torch.no_grad():
            all_features = []
            for i in range(0, len(X_train), batch_size):
                batch = X_train[i:i + batch_size]
                all_features.append(extract_fn(batch))
            cached_features = torch.cat(all_features, dim=0)

        return cached_features, trainable_projector

    def _restore_backbone_grad(self):
        """Restore backbone gradient state after frozen training."""
        backbone = getattr(self, 'backbone', None) or getattr(self, 'finetuning_model', None)
        if backbone is not None:
            backbone.requires_grad_(True)

    def _backbone_inference(self, x: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        """Run backbone in sub-chunks to avoid OOM on large candidate sets.

        During acquisition evaluation the full heldout set (e.g. 2048 sequences)
        is passed through the backbone in one call. For large foundation models
        (ESMC-600M, RiNALMo-Giga) this exceeds GPU memory. Sub-chunking keeps
        peak activation memory bounded.

        Training paths already use DataLoader with batch_size=32, so they do
        NOT need this wrapper.
        """
        backbone = getattr(self, 'backbone', None) or getattr(self, 'finetuning_model', None)
        if backbone is None:
            raise AttributeError("Model has no backbone or finetuning_model attribute")
        if x.shape[0] <= chunk_size:
            return backbone(x)
        chunks = []
        for i in range(0, x.shape[0], chunk_size):
            chunks.append(backbone(x[i:i + chunk_size]))
        return torch.cat(chunks, dim=0)

    def _maybe_embed(self, x: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        """Route input through backbone or pass through if already embeddings.

        Two bypass paths:
        1. backbone is None → frozen/precomputed path (like RF — no backbone
           in model, surrogate operates directly on float embedding tensors)
        2. _skip_backbone=True → optimizer already embedded inputs
           post-training for acquisition evaluation

        Note: Cannot use x.is_floating_point() inside the model because the
        constructor casts all inputs to float32, so token IDs are also float
        by the time they reach forward().
        """
        backbone = getattr(self, 'backbone', None) or getattr(self, 'finetuning_model', None)
        if backbone is None:
            return x  # frozen/precomputed path (like RF — no backbone in model)
        if getattr(self, '_skip_backbone', False):
            return x  # Optimizer already embedded the inputs
        return self._backbone_inference(x, chunk_size=chunk_size)



class GP(SurrogateModel, SingleTaskGP):
    """
    Standard Gaussian Process for regression with kernel-based uncertainty.

    Args:
        train_x: Training inputs [N, D]
        train_y: Training outputs [N, 1] or [N]
        likelihood: Gaussian likelihood for noise modeling
        covar_module: Kernel function (e.g., RBF, Matern)
        mean_module: Mean function (default: constant)
        standardize: Standardize outputs (default: True)
        normalize: Normalize inputs (default: False)
        initial_noise_val: Initial noise level (default: 1e-4)
        noise_constraint: Minimum noise (default: 1e-5)
        initial_outputscale_val: Initial output scale (default: 1.0)
        initial_lengthscale_val: Initial length scale (default: 1.0)
        gp_lr: Learning rate for hyperparameters (default: 0.2)
        reinitialize_each_iteration: If True (default), cold-start each BO iteration
        bottleneck_dim: If set, insert a trainable Linear+Activation projector
            (Linear(D, bottleneck_dim) + Activation, ...) before the kernel,
            co-trained with the GP hyperparameters via marginal log-likelihood.
            Architecture mirrors VBLL's MLP backbone; pairs with `bottleneck_layers`,
            `bottleneck_activation`, `bottleneck_lr`, `bottleneck_wd`. Mutually
            exclusive with `pca_dim`.
        bottleneck_layers: Number of (Linear, Activation) blocks in the bottleneck
            (default: 1, matches VBLL's `num_layers=1`).
        bottleneck_activation: Activation between linear layers (default: "elu").
        bottleneck_lr: Learning rate for the bottleneck params (default: 1e-3).
            Kept ~50× smaller than `gp_lr` to avoid the linear projector blowing
            up while the kernel hyperparameters are still finding their scale.
        bottleneck_wd: Weight decay on bottleneck params (default: 1e-3). First
            line of defense against the well-known DKL overfitting failure mode
            on small N (see Ober et al. 2021).
    """

    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        likelihood: Union[GaussianLikelihood, None] = None,
        covar_module: Union[Module, None] = None,
        mean_module: Union[Mean, None] = None,
        standardize: bool = True,
        normalize: bool = False,
        initial_noise_val: float = 1e-4,
        noise_constraint: float = 1e-5,
        initial_outputscale_val: float = 1.0,
        initial_lengthscale_val: float = 1.0,
        gp_lr: float = 0.2,
        reinitialize_each_iteration: bool = True,
        pca_dim: Optional[int] = None,
        pca_seed: int = 42,
        heldout_x: Optional[torch.Tensor] = None,
        bottleneck_dim: Optional[int] = None,
        bottleneck_layers: int = 1,
        bottleneck_activation: str = "elu",
        bottleneck_lr: float = 1e-3,
        bottleneck_wd: float = 1e-3,
    ) -> None:
        if pca_dim is not None and bottleneck_dim is not None:
            raise ValueError(
                "GP does not support pca_dim and bottleneck_dim simultaneously: "
                "frozen sklearn PCA before a trainable supervised projector "
                "defeats the purpose. Pick one."
            )

        self._reinitialize_each_iteration = reinitialize_each_iteration
        self.pca_dim = pca_dim
        self.pca_seed = pca_seed
        self.heldout_x = heldout_x
        self._pca_mean = None
        self._pca_components = None
        self._pca_bypass_in_forward = False

        # Fit + project train_x BEFORE passing to SingleTaskGP so the input
        # transform (Normalize) sees the reduced-dim tensor and stores the
        # correct shape on the module.
        if pca_dim is not None and train_x is not None and train_x.shape[-1] > pca_dim:
            train_x = self._fit_transform_pool(train_x, heldout_x)

        super().__init__(
            train_X=train_x,
            train_Y=train_y,
            likelihood=likelihood,
            covar_module=covar_module,
            mean_module=mean_module,
            outcome_transform=Standardize(train_y.shape[-1]) if standardize else None,
            input_transform=Normalize(train_x.shape[-1]) if normalize else None,
        )

        self.train_x = train_x
        self.train_y = train_y

        self.likelihood.noise_covar.register_constraint(
            "raw_noise", GreaterThan(noise_constraint)
        )

        hypers = {
            "likelihood.noise_covar.noise": torch.tensor(initial_noise_val),
            "covar_module.base_kernel.lengthscale": torch.tensor(
                initial_lengthscale_val
            ),
            "covar_module.outputscale": torch.tensor(initial_outputscale_val),
        }

        existing_parameters = {name for name, _ in self.named_parameters()}
        hypers_to_use = {
            k: torch.tensor(v)
            for k, v in hypers.items()
            if k in existing_parameters and v is not None
        }

        self.initialize(**hypers_to_use)
        self.gp_lr = gp_lr

        # Trainable bottleneck (shallow DKL). Built eagerly because train_x is
        # available here; weights are registered via nn.Module so .parameters()
        # picks them up for the MLL optimizer in fit(). When bottleneck_dim is
        # None this stays as nn.Identity() and forward() is a pure pass-through.
        self.bottleneck_dim = bottleneck_dim
        self.bottleneck_lr = bottleneck_lr
        self.bottleneck_wd = bottleneck_wd
        if bottleneck_dim is not None:
            self.bottleneck = _build_bottleneck(
                in_features=train_x.shape[-1],
                bottleneck_dim=bottleneck_dim,
                bottleneck_layers=bottleneck_layers,
                bottleneck_activation=bottleneck_activation,
            )
        else:
            self.bottleneck = nn.Identity()

        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def forward(self, x):
        # Apply the input transform (e.g. Normalize) during TRAINING, matching
        # botorch's SingleTaskGP.forward. Without this, with `normalize: true`
        # the GP is fit on raw embeddings but predicts on normalized ones (the
        # eval-time transform is applied in posterior()), a train/eval mismatch
        # that badly degrades the kernel fit on high-dim FM embeddings.
        # In eval, posterior() passes already-transformed inputs, so guard on
        # self.training to avoid double-transforming.
        if self.training:
            x = self.transform_inputs(x)
        # When the bottleneck is enabled, project the (now input_transform-
        # normalized) features through the trainable Linear+Activation stack
        # before the kernel.
        if self.bottleneck_dim is not None:
            x = self.bottleneck(x.to(dtype=torch.float32))
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def fit(self):
        self.train()
        self.likelihood.train()
        mll = ExactMarginalLogLikelihood(self.likelihood, self)
        mll.train()
        mll = mll.to(self.train_x)

        if self.bottleneck_dim is None:
            # No-bottleneck fast path — preserves byte-identical behavior with
            # the pre-bottleneck GP for back-compat with all existing configs.
            try:
                fit_gpytorch_mll(mll)
            except Exception as e:
                warnings.warn(f"GP.fit() failed: {e}. Model may be untrained.")
            return

        # DKL path: jointly optimize bottleneck weights + kernel hyperparams via
        # MLL with separate param groups. bottleneck_lr/bottleneck_wd target the
        # linear projector; gp_lr targets the kernel/mean/likelihood hyperparams.
        # Fit the feature projection and kernel parameters jointly.
        def gp_closure():
            optimizer.zero_grad()
            output = self(self.train_x)
            mll_loss = -mll(output, self.train_targets.squeeze())
            mll_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.parameters() if p.requires_grad], max_norm=1.0
            )
            grads = [p.grad for p in self.parameters() if p.requires_grad]
            return mll_loss, grads

        param_groups = [
            {
                "params": list(self.bottleneck.parameters()),
                "lr": self.bottleneck_lr,
                "weight_decay": self.bottleneck_wd,
            },
            {"params": list(self.covar_module.parameters()), "lr": self.gp_lr},
            {"params": list(self.mean_module.parameters()), "lr": self.gp_lr},
            {"params": list(self.likelihood.parameters()), "lr": self.gp_lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=self.gp_lr, weight_decay=0.0)

        try:
            fit_gpytorch_mll(
                mll,
                closure=gp_closure,
                optimizer=fit_gpytorch_mll_torch,
                optimizer_kwargs={"optimizer": optimizer},
            )
        except Exception as e:
            warnings.warn(f"GP.fit() (bottleneck path) failed: {e}. Model may be untrained.")

        del optimizer, mll
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    def predict(
        self, x, observation_noise=False, return_var=True, return_posterior=False
    ):
        self.eval()
        self.likelihood.eval()

        # Project test inputs into the same PCA subspace used at fit time.
        # No-op when pca_dim is None. The bottleneck (when enabled) is applied
        # later inside forward(), which posterior() invokes after the GP's
        # own input_transform; do NOT apply it here.
        x = self._apply_pca(x)

        with torch.no_grad():
            posterior = self.posterior(x, observation_noise=observation_noise)
        return (
            posterior
            if return_posterior
            else (posterior.mean, posterior.variance) if return_var else posterior.mean
        )

    def update_data(self, train_x: Tensor, train_y: Tensor) -> bool:
        """
        Update training data. GP requires re-instantiation.

        Args:
            train_x: New training inputs [N, D]
            train_y: New training targets [N, 1]

        Returns:
            False - GP always requires re-instantiation and full training.
        """
        self.train_x = train_x
        self.train_y = train_y
        return False
