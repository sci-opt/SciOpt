from __future__ import annotations
from typing import Union, Optional, Any
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, LinearLR, SequentialLR

from sciopt.surrogate_models.vbll_layers import Regression, OriginalRegression, tRegression, gaussian_kl
from sciopt.surrogate_models.vbll_distributions import Normal as VBLLNormal

from botorch.posteriors import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from sciopt.surrogate_models.gp import SurrogateModel


class VBLLPosterior(GPyTorchPosterior):
    """
    Wrapper to make VBLL predictions compatible with BoTorch acquisition functions.
    
    Converts VBLL's custom Normal/DenseNormal distributions to GPyTorch MultivariateNormal
    format that BoTorch expects.
    """
    
    def __init__(self, vbll_dist):
        mean = vbll_dist.mean
        
        # Handle different distribution types from VBLL
        if hasattr(vbll_dist, 'var'):
            cov = torch.diag_embed(vbll_dist.var)
        elif hasattr(vbll_dist, 'variance'):
            cov = torch.diag_embed(vbll_dist.variance)
        elif hasattr(vbll_dist, 'scale'):
            cov = torch.diag_embed(vbll_dist.scale ** 2)
        else:
            raise ValueError(f"Unsupported VBLL distribution type: {type(vbll_dist)}")
        
        mvn = MultivariateNormal(mean, cov)
        super().__init__(mvn)

    def rsample(self, sample_shape: torch.Size = torch.Size()):
        samples = super().rsample(sample_shape=sample_shape)
        # Squeeze trailing singleton for single-output regression
        if samples.dim() >= 1 and samples.shape[-1] == 1:
            samples = samples.squeeze(-1)
        return samples


class VBLL(SurrogateModel, nn.Module):
    """
    Variational Bayesian Last Layer with MLP backbone.
    
    Trains an MLP feature extractor with a Bayesian last layer that provides
    calibrated uncertainty estimates on cached foundation-model embeddings.
    
    Args:
        train_x: Training inputs [N, D]
        train_y: Training outputs [N, 1] or [N]
        hidden_features: Hidden units per layer (default: 64)
        num_layers: Number of hidden layers (default: 3)
        activation: Activation function - 'elu', 'relu', 'tanh', 'gelu' (default: 'elu')
        parameterization: Covariance type - 'dense', 'diagonal', 'lowrank', 'dense_precision'
        cov_rank: Rank for 'lowrank' parameterization
        prior_scale: Prior scale on weights (default: 1.0)
        wishart_scale: Wishart prior scale on noise (default: 1.0)
        dof: Wishart degrees of freedom (default: 1.0)
        vbll_layer_type: 'regression' (Gaussian) or 'tregression' (Student-t)
        standardize: Standardize targets to mean 0, variance 1 (default: True).
            As recommended in the VBLL paper for BO best practices.
        normalize: Normalize inputs to [0, 1] range (default: False).
            Useful for tabular/fingerprint data; normally disabled for cached
            foundation-model embeddings.
        num_epochs: Max training epochs (default: 3000)
        freeze_backbone: Only train last layer (default: False)
        patience: Early stopping patience. Set to False to disable early stopping (default: 100)
        batch_size: Mini-batch size (default: 32)
        gradient_accumulation_steps: Number of batches to accumulate gradients over (default: 1).
            Simulates larger effective batch size without increased memory.
            Effective batch size = batch_size * gradient_accumulation_steps.
        lr: Learning rate (default: 1e-3)
        wd: Weight decay for backbone (default: 1e-4)
        clip_val: Gradient clipping value (default: 1.0)
        device: 'cuda' or 'cpu' (default: auto-detect)
        enable_recursive_updates: Whether to enable recursive updates (default: True).
            When True and parameterization='dense_precision' with regression layer,
            uses O(n*d²) recursive Cholesky updates between BO iterations.
            When False, always retrains from scratch each iteration, using 'dense'
            parameterization for O(d²) trace computation instead of O(d³) inverse.
        event_trigger_threshold: Log-likelihood threshold for event-triggered retraining.
            If current LL falls below this value, full retraining is triggered instead
            of recursive updates. Use -inf to always use recursive updates. Only applies
            when enable_recursive_updates=True with dense_precision parameterization.
    
    Note:
        Regularization weight is dynamically set to 1/dataset_size.
    """
    
    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        # Network architecture
        hidden_features: int = 64,
        num_layers: int = 3,
        activation: str = 'elu',
        # VBLL configuration
        parameterization: str = 'dense_precision',
        cov_rank: Optional[int] = None,
        prior_scale: float = 1.0,
        wishart_scale: float = 1.0,
        dof: float = 1.0,
        vbll_layer_type: str = 'regression',
        # Data transforms
        standardize: bool = True,
        normalize: bool = False,
        # Training configuration
        num_epochs: int = 3000,
        freeze_backbone: bool = False,
        patience: Union[int, bool] = 100,
        batch_size: int = 32,
        gradient_accumulation_steps: int = 1,
        lr: float = 3e-4,
        wd: float = 1e-3,
        clip_val: float = 1.0,
        optimizer_class: type = torch.optim.AdamW,
        device: Optional[str] = None,
        enable_recursive_updates: bool = True,
        event_trigger_threshold: float = 0.0,
        reinitialize_each_iteration: bool = True,
        # LR scheduling
        scheduler: str = "none",
        scheduler_T_max: Optional[int] = None,
        scheduler_eta_min: float = 1e-6,
        scheduler_step_gamma: float = 0.95,
        # Warmup
        warmup_epochs: int = 0,
        # Loss smoothing for early stopping
        loss_smoothing: float = 0.0,
        # Convergence detection
        convergence_criterion: str = "patience",
        expma_n_window: int = 10,
        expma_rel_tol: float = 5e-4,
        expma_eta: float = 1.0,
        # Regularization-weight scaling: 'sqrt' → 1/sqrt(N) (legacy default);
        # 'linear' → 1/N (standard VBLL-paper per-sample ELBO normalization).
        regularization_scaling: str = "sqrt",
        # PCA dimensionality reduction (applied AFTER backbone, BEFORE head).
        # When set, fits PCA on the concatenation of training and heldout
        # embeddings once at fit() and projects all subsequent embeddings.
        pca_dim: Optional[int] = None,
        pca_seed: int = 42,
        heldout_x: Optional[torch.Tensor] = None,
    ):
        nn.Module.__init__(self)
        self._reinitialize_each_iteration = reinitialize_each_iteration
        self.pca_dim = pca_dim
        self.pca_seed = pca_seed
        self.heldout_x = heldout_x
        self._pca_mean = None
        self._pca_components = None
        self._pca_bypass_in_forward = False
        
        self.train_x = train_x if train_x is None else self._to_tensor(train_x)
        self.train_y = train_y if train_y is None else self._to_tensor(train_y)
        
        if self.train_y is not None and self.train_y.ndim == 1:
            self.train_y = self.train_y.unsqueeze(-1)
        
        self.in_features = self.train_x.shape[-1] if train_x is not None else None
        self.out_features = self.train_y.shape[-1] if train_y is not None else 1
        
        self.hidden_features = hidden_features
        self.num_layers = num_layers
        self.activation_name = activation
        self.enable_recursive_updates_config = enable_recursive_updates
        if regularization_scaling not in ("sqrt", "linear"):
            raise ValueError(
                f"regularization_scaling must be 'sqrt' or 'linear', got '{regularization_scaling}'"
            )
        self.regularization_scaling = regularization_scaling
        
        # If recursive updates disabled, use 'dense' for O(d²) trace instead of 'dense_precision'
        if not enable_recursive_updates and parameterization == 'dense_precision':
            self.parameterization = 'dense'
        else:
            self.parameterization = parameterization
        
        self.cov_rank = cov_rank
        self.prior_scale = prior_scale
        self.wishart_scale = wishart_scale
        self.dof = dof
        self.vbll_layer_type = vbll_layer_type
        
        # Data transforms (best practice for BO per VBLL paper)
        self.standardize = standardize
        
        # Input normalization (useful for tabular/fingerprint data)
        self.normalize = normalize
        
        if vbll_layer_type not in ['regression', 'regression_original', 'tregression']:
            raise ValueError(
                f"vbll_layer_type must be one of ['regression', 'regression_original', 'tregression'], got '{vbll_layer_type}'"
            )
        
        self.num_epochs = num_epochs
        self.freeze_backbone = freeze_backbone
        self.patience = patience
        self.batch_size = batch_size
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.lr = lr
        self.wd = wd
        self.clip_val = clip_val
        self.optimizer_class = optimizer_class

        # LR scheduling
        self.scheduler = scheduler
        self.scheduler_T_max = scheduler_T_max
        self.scheduler_eta_min = scheduler_eta_min
        self.scheduler_step_gamma = scheduler_step_gamma
        self.warmup_epochs = warmup_epochs

        # Loss smoothing and convergence detection
        self.loss_smoothing = loss_smoothing
        self.convergence_criterion = convergence_criterion
        self.expma_n_window = expma_n_window
        self.expma_rel_tol = expma_rel_tol
        self.expma_eta = expma_eta

        # Recursive updates: only supported for dense_precision + Gaussian regression + enabled in config
        # (Student-t regression has additional parameters that can't be updated recursively)
        if (self.enable_recursive_updates_config and
            self.parameterization == 'dense_precision' and
            self.vbll_layer_type in ('regression', 'regression_original')):
            self.use_recursive_updates = True
            self.event_trigger_threshold = event_trigger_threshold
        else:
            self.use_recursive_updates = False
            self.event_trigger_threshold = None
        
        self._last_full_train_size = 0
        
        if device is not None:
            self.device = torch.device(device)
        else:
            inferred_device = None
            if isinstance(self.train_x, torch.Tensor):
                inferred_device = self.train_x.device
            if inferred_device is None and isinstance(self.train_y, torch.Tensor):
                inferred_device = self.train_y.device
            if inferred_device is None:
                inferred_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.device = inferred_device
        
        if self.in_features is not None:
            self._build_network()
            self.to(self.device)
    
    def _to_tensor(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert numpy array or tensor to torch tensor."""
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float()
        return x.float()
    
    @property
    def num_outputs(self) -> int:
        """BoTorch-compatible: number of outputs per data point.

        Required by botorch acquisition wrappers (e.g. LogExpectedImprovement)
        that inspect `model.num_outputs` during construction.
        """
        return int(self.out_features or 1)

    def _build_network(self):
        """Build the VBLL network architecture with MLP backbone.

        When ``num_layers=0``, the backbone is an identity (no trainable
        layers) and the VBLL head receives features directly at
        ``in_features`` dimensionality.  This enables a minimal
        architecture: projection → VBLL head with no intermediate MLP.
        """
        if self.num_layers == 0:
            self.backbone = nn.Identity()
            self._build_head(self.in_features)
            return

        activation_map = {
            'elu': nn.ELU(),
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
        }
        self.activation = activation_map.get(self.activation_name, nn.ELU())

        layers = []
        layers.append(nn.Linear(self.in_features, self.hidden_features))
        layers.append(self.activation)

        for _ in range(self.num_layers - 1):
            layers.append(nn.Sequential(
                nn.Linear(self.hidden_features, self.hidden_features),
                self.activation
            ))

        self.backbone = nn.Sequential(*layers)
        self._build_head(self.hidden_features)
    
    def _reg_weight_for(self, n):
        """Compute the variational KL regularization weight for a given dataset size.

        `sqrt` (default, legacy): 1/sqrt(N) — preserved for backwards compatibility
          with every VBLL run in this codebase prior to the lowrank variant.
        `linear`: 1/N — standard per-sample ELBO normalization from the VBLL
          paper (Harrison et al. 2024). Use via `regularization_scaling: linear`.
        """
        n = max(int(n), 1)
        if self.regularization_scaling == "linear":
            return 1.0 / n
        return 1.0 / np.sqrt(n)

    def _compute_heldout_backbone_embeddings(self, chunk_size: int = 32) -> Optional[torch.Tensor]:
        """Return backbone embeddings for ``self.heldout_x`` (or ``None`` if unset).

        Used by the PCA path to include heldout candidates in the PCA fit pool.
        Picks the same extraction function that ``_freeze_backbone_for_training``
        uses, so the pooled features live in the same representation space.
        """
        if self.heldout_x is None or self.heldout_x.numel() == 0 or self.backbone is None:
            return None
        trainable_proj = getattr(self, "_trainable_projector", False)
        if trainable_proj and hasattr(self.backbone, "get_embeddings"):
            extract_fn = self.backbone.get_embeddings
        else:
            extract_fn = self.backbone
        chunks = []
        with torch.no_grad():
            for i in range(0, self.heldout_x.shape[0], chunk_size):
                batch = self.heldout_x[i : i + chunk_size].to(self.device)
                chunks.append(extract_fn(batch).detach())
        return torch.cat(chunks, dim=0)

    def _build_head(self, backbone_output_dim: int):
        """Build the VBLL head layer."""
        # If PCA reduces the embedding dimension, the head consumes the
        # projected representation — so the head's input size is pca_dim,
        # not the raw backbone output dim.
        if self.pca_dim is not None and backbone_output_dim > self.pca_dim:
            backbone_output_dim = self.pca_dim
        dataset_size = len(self.train_x) if self.train_x is not None and len(self.train_x) > 0 else 1
        self.regularization_weight = self._reg_weight_for(dataset_size)
        
        _head_map = {
            'regression': Regression,
            'regression_original': OriginalRegression,
            'tregression': tRegression,
        }
        head_cls = _head_map[self.vbll_layer_type]
        self.head = head_cls(
            in_features=backbone_output_dim,
            out_features=self.out_features,
            regularization_weight=self.regularization_weight,
            parameterization=self.parameterization,
            prior_scale=self.prior_scale,
            wishart_scale=self.wishart_scale,
            cov_rank=self.cov_rank,
            dof=self.dof,
        )
    
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass through the network."""
        x = x.to(self.device)
        features = self._maybe_embed(x)
        # PCA dimensionality reduction (no-op when disabled or while the
        # fit-time MLL loop feeds pre-projected cached features).
        features = self._apply_pca(features)
        if self.normalize:
            features = self._normalize_inputs(features)
        return self.head(features)
    
    def _get_param_groups(self) -> list:
        """Get parameter groups for optimizer. Override in subclass for different LRs."""
        if self.freeze_backbone:
            return [{'params': self.head.parameters(), 'weight_decay': 0.0}]
        return [
            {'params': self.backbone.parameters(), 'weight_decay': self.wd},
            {'params': self.head.parameters(), 'weight_decay': 0.0}
        ]
    
    def fit(self, verbose: bool = False):
        """Train the VBLL model with early stopping on ELBO loss."""
        if self.train_x is None or self.train_y is None:
            raise ValueError("Cannot fit model without training data.")
        
        if not hasattr(self, 'head') or self.head is None:
            if self.in_features is None:
                self.in_features = self.train_x.shape[-1]
            if self.out_features is None:
                self.out_features = self.train_y.shape[-1] if self.train_y.ndim > 1 else 1
            self._build_network()
            self.to(self.device)
        
        X_train = self.train_x.to(self.device)
        Y_train = self.train_y.to(self.device)

        # Standardize targets (best practice for BO per VBLL paper)
        if self.standardize:
            Y_train = self._standardize_targets(Y_train)

        self.regularization_weight = self._reg_weight_for(len(X_train))
        self.head.regularization_weight = self.regularization_weight

        # When backbone is frozen, disable gradients and pre-compute features once
        # to avoid redundant forward/backward passes through the backbone every epoch.
        # If the backbone has a trainable projector, cache LLM outputs (pre-projection)
        # so the projector can be trained jointly with the head.
        # Guard: skip when backbone=None (precomputed embeddings — no backbone to freeze).
        self._trainable_projector = False
        if self.freeze_backbone and self.backbone is not None:
            cached_features, self._trainable_projector = self._freeze_backbone_for_training(
                X_train, self.batch_size)
            # Fit PCA on (train ∪ heldout) embeddings and project cached
            # training features. _pca_bypass_in_forward prevents forward()
            # from re-projecting the already-projected cached tensor inside
            # the training loop.
            if self.pca_dim is not None and cached_features.shape[-1] > self.pca_dim:
                heldout_emb = self._compute_heldout_backbone_embeddings()
                cached_features = self._fit_transform_pool(cached_features, heldout_emb)
                self._pca_bypass_in_forward = True
            if self.normalize:
                if self._trainable_projector:
                    with torch.no_grad():
                        init_proj = self.backbone.projector(cached_features)
                    self._compute_input_stats(init_proj)
                    del init_proj
                else:
                    cached_features = self._compute_input_stats(cached_features)
            dataset = torch.utils.data.TensorDataset(cached_features, Y_train)
        else:
            # Compute PCA and normalization statistics from the initial embeddings.
            if self.pca_dim is not None or self.normalize:
                with torch.no_grad():
                    init_emb = self._maybe_embed(X_train)
                if self.pca_dim is not None and init_emb.shape[-1] > self.pca_dim:
                    heldout_emb = self._compute_heldout_backbone_embeddings()
                    self._fit_transform_pool(init_emb, heldout_emb)
                    # Apply the fitted PCA basis during each forward pass.
                if self.normalize:
                    init_emb_projected = self._apply_pca(init_emb)
                    self._compute_input_stats(init_emb_projected)
                    del init_emb_projected
                del init_emb
            dataset = torch.utils.data.TensorDataset(X_train, Y_train)

        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        optimizer = self.optimizer_class(self._get_param_groups(), lr=self.lr)

        # Build LR scheduler (cosine or step), optionally chained with linear warmup
        if self.scheduler == "cosine":
            T_max = self.scheduler_T_max or self.num_epochs
            if self.warmup_epochs > 0:
                T_max = T_max - self.warmup_epochs
            main_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, T_max), eta_min=self.scheduler_eta_min)
        elif self.scheduler == "step":
            main_scheduler = StepLR(optimizer, step_size=1, gamma=self.scheduler_step_gamma)
        else:
            main_scheduler = None

        if self.warmup_epochs > 0 and main_scheduler is not None:
            warmup_sched = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=self.warmup_epochs)
            lr_scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, main_scheduler], milestones=[self.warmup_epochs])
        elif self.warmup_epochs > 0:
            lr_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=self.warmup_epochs)
        else:
            lr_scheduler = main_scheduler

        # GradScaler for inf/NaN protection during mixed-precision training.
        # scaler.step() skips the optimizer update when gradients contain
        # inf/NaN, preventing weight corruption from AMP instability.
        use_amp = self.backbone is not None and hasattr(self.backbone, 'amp') and self.backbone.amp
        scaler = GradScaler('cuda', enabled=use_amp) if torch.cuda.is_available() else None

        best_loss = float('inf')
        # Pre-allocate a CPU buffer for best-state checkpointing.
        # Using copy_() into a fixed buffer avoids allocating a new dict
        # (and new CPU tensors) on every improvement.
        best_state_buf = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        best_state_valid = False
        patience_counter = 0

        self.train()
        final_epoch = self.num_epochs
        early_stopped = False
        smoothed_loss = None

        # ExpMA convergence detection state
        if self.convergence_criterion in ("expma", "both"):
            expma_weights = torch.exp(torch.linspace(-self.expma_eta, 0, self.expma_n_window))
            expma_weights = expma_weights / expma_weights.sum()
            loss_history = []
            expma_converged = False
        else:
            expma_converged = False

        for epoch in range(self.num_epochs):
            epoch_losses = []
            optimizer.zero_grad()  # Zero once at epoch start

            for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
                if self._trainable_projector:
                    # batch_x is cached LLM output; apply trainable projector
                    features = self.backbone.projector(batch_x)
                    if self.normalize:
                        features = self._normalize_inputs(features)
                    output = self.head(features)
                elif self.freeze_backbone and self.backbone is not None:
                    # batch_x is cached full backbone output (+ normalized if no projector)
                    output = self.head(batch_x)
                else:
                    # Precomputed embedding path (_maybe_embed passes through).
                    output = self(batch_x)
                loss = output.train_loss_fn(batch_y)

                # Scale loss by accumulation steps for correct gradient magnitude
                loss = loss / self.gradient_accumulation_steps

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Accumulate gradients and step optimizer every N batches
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                        optimizer.step()
                    optimizer.zero_grad()

                # Store unscaled loss for monitoring
                epoch_losses.append(loss.item() * self.gradient_accumulation_steps)

            # Handle remaining accumulated gradients at epoch end
            if (batch_idx + 1) % self.gradient_accumulation_steps != 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], self.clip_val)
                    optimizer.step()
                optimizer.zero_grad()

            avg_loss = np.mean(epoch_losses)

            # Loss smoothing: EMA-smoothed loss for early stopping comparison
            if self.loss_smoothing > 0 and smoothed_loss is not None:
                smoothed_loss = self.loss_smoothing * smoothed_loss + (1 - self.loss_smoothing) * avg_loss
            else:
                smoothed_loss = avg_loss

            # Use smoothed loss for improvement check; save actual weights on improvement
            comparison_loss = smoothed_loss
            if comparison_loss < best_loss:
                best_loss = comparison_loss
                # Overwrite pre-allocated CPU buffer in-place (no new allocations).
                # Some models (e.g. NTv3 rotary embeddings) lazily register
                # buffers during the first forward pass, so handle new keys.
                for k, v in self.state_dict().items():
                    if k in best_state_buf:
                        best_state_buf[k].copy_(v, non_blocking=True)
                    else:
                        best_state_buf[k] = v.detach().cpu().clone()
                best_state_valid = True
                patience_counter = 0
            else:
                patience_counter += 1

            # ExpMA convergence detection
            if self.convergence_criterion in ("expma", "both"):
                loss_history.append(avg_loss)
                if len(loss_history) >= self.expma_n_window + 1:
                    prev_window = torch.tensor(loss_history[-(self.expma_n_window + 1):-1])
                    curr_window = torch.tensor(loss_history[-self.expma_n_window:])
                    prev_ma = (prev_window * expma_weights).sum()
                    curr_ma = (curr_window * expma_weights).sum()
                    rel_delta = (prev_ma - curr_ma).abs() / prev_ma.abs().clamp(min=1e-10)
                    if rel_delta < self.expma_rel_tol:
                        expma_converged = True

            # Determine whether to stop
            should_stop = False
            if self.convergence_criterion == "patience":
                should_stop = self.patience is not False and patience_counter >= self.patience
            elif self.convergence_criterion == "expma":
                should_stop = expma_converged
            elif self.convergence_criterion == "both":
                should_stop = (self.patience is not False and patience_counter >= self.patience) or expma_converged

            if should_stop:
                final_epoch = epoch + 1
                early_stopped = True
                break

            # Step LR scheduler after convergence check (so stopping sees current LR's effect)
            if lr_scheduler is not None:
                lr_scheduler.step()

        self._last_fit_stats = {
            "epochs": final_epoch,
            "max_epochs": self.num_epochs,
            "early_stopped": early_stopped,
            "best_loss": best_loss,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "effective_batch_size": self.batch_size * self.gradient_accumulation_steps,
            "convergence_criterion": self.convergence_criterion,
            "scheduler": self.scheduler,
        }
        if self.convergence_criterion in ("expma", "both"):
            self._last_fit_stats["expma_converged"] = expma_converged

        if best_state_valid:
            self.load_state_dict({k: v.to(self.device) for k, v in best_state_buf.items()})

        # Compute ELBO component breakdown for logging (no grad, single pass)
        try:
            self.eval()
            with torch.no_grad():
                if self._trainable_projector:
                    # cached_features are pre-projection; apply projector
                    feats = self.backbone.projector(cached_features)
                elif self.freeze_backbone and self.backbone is not None:
                    feats = cached_features
                else:
                    feats_list = []
                    for i in range(0, len(X_train), self.batch_size):
                        feats_list.append(self._maybe_embed(X_train[i:i + self.batch_size]))
                    feats = torch.cat(feats_list, dim=0)
                W = self.head.W()
                noise = self.head.noise()
                pred_mean = (W.mean @ feats[..., None]).squeeze(-1)
                pred_density = VBLLNormal(pred_mean, noise.scale)
                pred_ll = pred_density.log_prob(Y_train).mean().item()
                trace_val = 0.5 * (
                    W.covariance_weighted_inner_prod(feats.unsqueeze(-2)[..., None]) * noise.trace_precision
                ).mean().item()
                kl_val = gaussian_kl(W, self.head.prior_scale).item()
                wishart_val = (
                    self.head.dof * noise.logdet_precision - 0.5 * self.head.wishart_scale * noise.trace_precision
                ).item()
                self._last_fit_stats["elbo/pred_likelihood"] = pred_ll
                self._last_fit_stats["elbo/trace_term"] = trace_val
                self._last_fit_stats["elbo/kl_term"] = kl_val
                self._last_fit_stats["elbo/wishart_term"] = wishart_val
                self._last_fit_stats["elbo/regularization_weight"] = self.regularization_weight
        except Exception:
            pass  # Don't fail the run if decomposition logging fails
        
        # Free optimizer, scaler, and scheduler state memory
        del optimizer, scaler, lr_scheduler

        # Re-enable backbone gradients if they were disabled for caching
        if self.freeze_backbone:
            self._restore_backbone_grad()

        # Release the PCA bypass so predict-time forward() re-applies PCA to
        # unprojected embeddings (e.g. from the optimizer's cached acquisition
        # pool). Harmless when pca_dim is None.
        self._pca_bypass_in_forward = False

        self.eval()
        
        if self.use_recursive_updates:
            self._last_full_train_size = len(self.train_x)
    
    def _normalize_x(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize inputs to [0, 1] using stored statistics from fit()."""
        if self.normalize:
            return self._normalize_inputs(x)
        return x
    
    def _unstandardize(self, mean: torch.Tensor, variance: torch.Tensor) -> tuple:
        """Transform predictions back to original scale if standardization was used."""
        if self.standardize:
            mean = self._unstandardize_mean(mean)
            variance = self._unstandardize_variance(variance)
        return mean, variance
    
    def predict(
        self, 
        x: torch.Tensor, 
        observation_noise: bool = True,
        return_var: bool = True,
        return_posterior: bool = False
    ) -> Union[torch.Tensor, tuple, VBLLPosterior]:
        """Make predictions, returning mean/variance or VBLLPosterior."""
        self.eval()
        x = x.to(self.device)

        context = torch.no_grad() if not x.requires_grad else torch.enable_grad()
        with context:
            vbll_output = self(x)  # forward() handles backbone + normalize + head
            predictive = vbll_output.predictive
            
            mean = predictive.mean
            
            if hasattr(predictive, 'var'):
                variance = predictive.var
            elif hasattr(predictive, 'variance'):
                variance = predictive.variance
            elif hasattr(predictive, 'scale'):
                variance = predictive.scale ** 2
            else:
                raise ValueError(f"Cannot extract variance from {type(predictive)}")
            
            # Unstandardize predictions back to original scale
            mean, variance = self._unstandardize(mean, variance)
            
            if return_posterior:
                transformed_dist = VBLLNormal(mean, torch.sqrt(variance))
                return VBLLPosterior(transformed_dist)
            elif return_var:
                return mean, variance
            else:
                return mean
    
    def sample_weights(self, n_samples: int = 1) -> torch.Tensor:
        """Sample weight vectors from the variational posterior q(w).
        
        For Thompson sampling: ŵ ~ q_η(w)
        
        Args:
            n_samples: Number of weight samples to draw
            
        Returns:
            Sampled weights [n_samples, out_features, in_features]
        """
        self.eval()
        W_dist = self.head.W()  # Distribution over weights
        return W_dist.rsample(sample_shape=torch.Size([n_samples]))
    
    def compute_f_with_weights(
        self, 
        x: torch.Tensor, 
        w_samples: torch.Tensor
    ) -> torch.Tensor:
        """Compute function values using sampled weights: f̂(x) = ŵᵀφ(x).
        
        For Thompson sampling, this computes deterministic function values
        given a weight sample and input features.
        
        Args:
            x: Input tensor [N, D] (raw inputs, will be passed through backbone)
            w_samples: Sampled weights [n_samples, out_features, in_features]
            
        Returns:
            Function values [n_samples, N, out_features] in original (unstandardized) scale
        """
        self.eval()
        x = x.to(self.device)

        with torch.no_grad():
            features = self._maybe_embed(x)  # [N, in_features]
            if self.normalize:
                features = self._normalize_inputs(features)

            # Compute ŵᵀφ(x) for each weight sample
            # w_samples: [n_samples, out_features, in_features]
            # features: [N, in_features]
            # Result: [n_samples, N, out_features]
            f_values = torch.einsum('soi,ni->sno', w_samples, features)
            
            # Unstandardize the function values back to original scale
            if self.standardize:
                f_values = self._unstandardize_mean(f_values)
            
            return f_values

    def compute_covariance_weighted_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute covariance-weighted features z(φ(x)) for the VBLL head posterior.

        Returns z such that, for single-output VBLL heads:
            ||z(φ(x))||^2 = φ(x)^T Σ φ(x)
            z(φ(x))^T z(φ(x')) = φ(x)^T Σ φ(x')

        This is used for batch diversity heuristics (e.g., projection residual) in TS.

        Notes:
            Only supports single-output heads (out_features == 1), matching TS.
        """
        features = self.compute_features(x)  # [N, d]
        W_dist = self.head.W()

        # Enforce single-output semantics (TS already requires this)
        if not hasattr(W_dist, "mean") or W_dist.mean.dim() != 2:
            raise RuntimeError(f"Unexpected weight distribution mean shape: {getattr(W_dist, 'mean', None)}")
        out_dim = int(W_dist.mean.shape[0])
        if out_dim != 1:
            raise RuntimeError(
                f"Covariance-weighted features only supported for single-output heads; got out={out_dim}"
            )
        if not hasattr(W_dist, "covariance_weighted_transform"):
            raise RuntimeError(
                "Weight distribution does not implement covariance_weighted_transform(). "
                "Update vbll_distributions.py to support this parameterization."
            )

        with torch.no_grad():
            z = W_dist.covariance_weighted_transform(features)
        return z

    def compute_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute backbone features φ(x) used by the Bayesian last layer.

        This matches the preprocessing used in Thompson sampling:
        - move inputs to model device
        - apply optional input normalization
        - run backbone to produce feature vectors

        Args:
            x: Input tensor [N, D]

        Returns:
            Feature tensor φ(x) with shape [N, d]
        """
        self.eval()
        x = x.to(self.device)
        with torch.no_grad():
            features = self._maybe_embed(x)
            if self.normalize:
                features = self._normalize_inputs(features)
        return features

    def covariance_weighted_features(self, features: torch.Tensor) -> torch.Tensor:
        """Compute covariance-weighted features z such that z(u)^T z(v) = u^T Σ v.

        For a Bayesian linear head with weight posterior q(w)≈N(μ,Σ), this produces
        a transform z(φ) that makes the posterior geometry Euclidean. This is used
        for projection-residual batch diversity without relying on polarization.

        Notes:
            - Only supported for single-output regression (out_features == 1),
              which is also required by SciOpt's Thompson sampling path.

        Args:
            features: Feature tensor φ with shape [N, d]

        Returns:
            z(features) with shape [N, d] (dense/diag/dense_precision) or [N, d+r] (lowrank)
        """
        self.eval()
        if int(self.out_features) != 1:
            raise RuntimeError(
                f"covariance_weighted_features requires single-output models, got out_features={self.out_features}"
            )

        W_dist = self.head.W()
        with torch.no_grad():
            z = W_dist.covariance_weighted_transform(features)

        # Squeeze the output dimension batch if present (out_features=1)
        # Many distributions are batched over out_features.
        if z.dim() >= 3 and z.shape[0] == 1:
            z = z.squeeze(0)

        return z

    def covariance_weighted_features_from_x(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience wrapper: compute z(φ(x)) directly from raw inputs x."""
        phi = self.compute_features(x)
        return self.covariance_weighted_features(phi)
    
    def thompson_sample(self, x: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Perform Thompson sampling: sample weights once, compute f for all x.
        
        Implements:
            ŵ ~ q_η(w)
            f̂(x) = ŵᵀφ(x)
        
        Args:
            x: Candidate points [N, D]
            n_samples: Number of posterior function samples
            
        Returns:
            Function samples [n_samples, N] (squeezed if out_features=1)
        """
        w_samples = self.sample_weights(n_samples)
        f_values = self.compute_f_with_weights(x, w_samples)
        
        # Squeeze output dimension if single-output regression
        if f_values.shape[-1] == 1:
            f_values = f_values.squeeze(-1)  # [n_samples, N]
        
        return f_values
    
    def posterior(
        self,
        X: torch.Tensor,
        observation_noise: bool = False,
        posterior_transform: Optional[object] = None,
        **kwargs,
    ) -> VBLLPosterior:
        """Compute posterior distribution (BoTorch-compatible interface)."""
        if hasattr(X, "device") and X.device != self.device:
            self.to(X.device)
            self.device = X.device
        if X.ndim == 3:
            X = X.squeeze(-2)
        
        posterior = self.predict(X, observation_noise=observation_noise, return_posterior=True)
        
        if posterior_transform is not None:
            try:
                posterior = posterior_transform(posterior)
            except Exception:
                pass
        return posterior
    
    def _supports_warm_start(self) -> bool:
        """VBLL supports warm-start when using dense_precision with recursive updates."""
        return self.use_recursive_updates
    
    def update_data(self, train_x: torch.Tensor, train_y: torch.Tensor) -> bool:
        """Update training data. Uses recursive updates if conditions are met, else signals retrain needed.

        This method does NOT reinitialize model parameters. When it returns False,
        the caller (BO loop) must create a new VBLL instance and call fit() to
        reinitialize and train from scratch per Algorithm 1 lines 5-6.

        Recursive updates are only supported for:
        - parameterization='dense_precision'
        - vbll_layer_type='regression' (Gaussian, not Student-t)

        Args:
            train_x: All training inputs [N, D]
            train_y: All training targets [N, 1]

        Returns:
            True if recursive update was performed (model ready to use),
            False if caller must re-instantiate model and call fit().
        """
        # Fast path: skip when recursive updates are disabled
        if not self.use_recursive_updates:
            return False

        self.train_x = self._to_tensor(train_x)
        self.train_y = self._to_tensor(train_y)

        if self.train_y.ndim == 1:
            self.train_y = self.train_y.unsqueeze(-1)

        if self.in_features is None:
            self.in_features = self.train_x.shape[-1]
            self.out_features = self.train_y.shape[-1]

        current_size = len(self.train_x)
        new_points = current_size - self._last_full_train_size

        can_recursive = (
            self._last_full_train_size > 0
            and new_points > 0
            and hasattr(self, 'head')
        )
        
        if can_recursive:
            ll = self._compute_log_likelihood()
            # Event-triggered retraining: if log-likelihood drops below threshold,
            # the model has degraded and needs full retraining. Otherwise, use
            # efficient recursive update. A threshold of 0 or negative infinity
            # effectively disables event-triggered retraining (always recursive).
            if ll is None or ll < self.event_trigger_threshold:
                # Model performance degraded - signal need for full retrain
                return False
            try:
                self._update_last_layer_recursive()
                return True
            except Exception:
                return False
        
        return False
    
    def _standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        """Standardize Y values using stored statistics from fit()."""
        y_mean = getattr(self, '_y_mean', None)
        if self.standardize and y_mean is not None:
            return (y - y_mean.to(y.device)) / self._y_std.to(y.device)
        return y
    
    def _compute_log_likelihood(self) -> Optional[float]:
        """Compute log-likelihood of NEW data points under current model for event-triggered retraining.
        
        Per the VBLL paper: "re-train the full model if the log predictive likelihood 
        of the new data under the model is below some threshold."
        """
        if not hasattr(self, 'head') or self.train_x is None or self.train_y is None:
            return None
        
        new_points = len(self.train_x) - self._last_full_train_size
        if new_points <= 0:
            return None
        
        try:
            self.eval()
            with torch.no_grad():
                # Evaluate only on NEW data points, not the full dataset
                X_new = self.train_x[-new_points:].to(self.device)
                Y_new = self.train_y[-new_points:].to(self.device)
                Y_new = self._standardize_y(Y_new)
                features = self._maybe_embed(X_new)
                if self.normalize:
                    features = self._normalize_inputs(features)
                predictive = self.head.predictive(features)
                log_prob = predictive.log_prob(Y_new).sum(-1).mean()
                return log_prob.item()
        except Exception:
            return None
    
    def _update_last_layer_recursive(self):
        """Perform O(n*d²) recursive Cholesky update of VBLL last layer for new data points.
        
        Uses rank-1 Cholesky updates for the precision matrix and triangular solves
        for the mean, avoiding O(d³) matrix inversions. Total complexity is O(n*d²)
        where n is the number of new points and d is the feature dimension.
        """
        if not hasattr(self, 'head'):
            self._build_network()
            self.to(self.device)
            return
        
        new_points = len(self.train_x) - self._last_full_train_size
        if new_points <= 0:
            return
        
        try:
            self.eval()
            with torch.no_grad():
                new_x = self.train_x[-new_points:].to(self.device)
                new_y = self.train_y[-new_points:].to(self.device)
                new_y = self._standardize_y(new_y)
                new_features = self._maybe_embed(new_x)
                if self.normalize:
                    new_features = self._normalize_inputs(new_features)

                W = self.head.W()
                if not hasattr(W, 'recursive_update'):
                    raise ValueError("Recursive updates require DenseNormalPrec distribution")
                
                noise = self.head.noise()
                noise_var = noise.var  # Use the var property from Normal distribution
                new_chol, new_loc = W.recursive_update(new_features, new_y, noise_var)
                
                # Update head parameters correctly to match Regression.W() reconstruction
                self.head.W_mean.data = new_loc
                diag = torch.diagonal(new_chol, dim1=-2, dim2=-1)
                self.head.W_logdiag.data = torch.log(diag)
                # Store only strictly lower triangular part (diagonal reconstructed from W_logdiag)
                self.head.W_offdiag.data = torch.tril(new_chol, diagonal=-1)
                
                # Update regularization weight for new dataset size
                self._last_full_train_size = len(self.train_x)
                self.regularization_weight = self._reg_weight_for(self._last_full_train_size)
                self.head.regularization_weight = self.regularization_weight
                
        except Exception as e:
            print(f"Recursive update failed: {e}, signaling full retrain")
            raise  # Let update_data() catch this and return False

