import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from collections.abc import Callable
import abc
import warnings
from typing import Optional, Union

# Credit to https://github.com/brentyi/fannypack/blob/2888aa5d969824ac1e1a528264674ece3f4703f9/fannypack/utils/_math.py
def cholesky_inverse(u: torch.Tensor, upper: bool = False) -> torch.Tensor:
    """Alternative to `torch.cholesky_inverse()`, with support for batch dimensions.

    Relevant issue tracker: https://github.com/pytorch/pytorch/issues/7500

    Args:
        u (torch.Tensor): Triangular Cholesky factor. Shape should be `(*, N, N)`.
        upper (bool, optional): Whether to consider the Cholesky factor as a lower or
            upper triangular matrix.

    Returns:
        torch.Tensor:
    """
    if u.dim() == 2 and not u.requires_grad:
        return torch.cholesky_inverse(u, upper=upper)
    return torch.cholesky_solve(torch.eye(u.size(-1), device=u.device, dtype=u.dtype).expand(u.size()), u, upper=upper)

# Credit to https://github.com/brentyi/fannypack/blob/2888aa5d969824ac1e1a528264674ece3f4703f9/fannypack/utils/_math.py
def cholupdate(
    L: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[Union[torch.Tensor, float]] = None,
) -> torch.Tensor:
    """Batched rank-1 Cholesky update.

    Computes the Cholesky decomposition of `RR^T + weight * xx^T`.

    Args:
        L (torch.Tensor): Lower triangular Cholesky decomposition of a PSD matrix. Shape
            should be `(*, matrix_dim, matrix_dim)`.
        x (torch.Tensor): Rank-1 update vector. Shape should be `(*, matrix_dim)`.
        weight (torch.Tensor or float, optional): Set to -1 for "downdate". Shape must
            be broadcastable with `(*, matrix_dim)`.

    Returns:
        torch.Tensor: New L matrix. Same shape as L.
    """
    # Expected shapes: (*, dim, dim) and (*, dim)
    batch_dims = L.shape[:-2]
    matrix_dim = x.shape[-1]
    assert x.shape[:-1] == batch_dims
    assert matrix_dim == L.shape[-1] == L.shape[-2]

    # Flatten batch dimensions, and clone for tensors we need to mutate
    L = L.reshape((-1, matrix_dim, matrix_dim))
    x = x.reshape((-1, matrix_dim)).clone()
    L_out_cols = []

    sign: Union[float, torch.Tensor]
    if weight is None:
        sign = L.new_ones((1,))
    elif isinstance(weight, float):
        x = x * np.sqrt(np.abs(weight))
        sign = float(np.sign(weight))
    else:
        x = x * torch.sqrt(torch.abs(weight))
        sign = torch.sign(weight)

    # Cholesky update; mostly copied from Wikipedia:
    # https://en.wikipedia.org/wiki/Cholesky_decomposition
    for k in range(matrix_dim):
        r = torch.sqrt(L[:, k, k] ** 2 + sign * x[:, k] ** 2)
        c = (r / L[:, k, k])[:, None]
        s = (x[:, k] / L[:, k, k])[:, None]

        # We build output column-by-column to avoid in-place modification errors
        L_out_col = torch.zeros_like(L[:, :, k])
        L_out_col[:, k] = r
        L_out_col[:, k + 1 :] = (L[:, k + 1 :, k] + sign * s * x[:, k + 1 :]) / c
        L_out_cols.append(L_out_col)

        # We clone x at each iteration, also to avoid in-place modification errors
        x_next = x.clone()
        x_next[:, k + 1 :] = c * x[:, k + 1 :] - s * L_out_col[:, k + 1 :]
        x = x_next

    L_out = torch.stack(L_out_cols, dim=2)
    return L_out.reshape(batch_dims + (matrix_dim, matrix_dim))

def get_parameterization(p):
  if p in cov_param_dict:
    return cov_param_dict[p]
  else:
    raise ValueError('Must specify a valid covariance parameterization.')

def tp(M):
    return M.transpose(-1,-2)

def sym(M):
    return (M + tp(M))/2.

class Normal(torch.distributions.Normal):
    def __init__(self, loc, chol):
        super(Normal, self).__init__(loc, chol)

    @property
    def mean(self):
        return self.loc

    @property
    def var(self):
        return self.scale ** 2

    @property
    def chol_covariance(self):
        return torch.diag_embed(self.scale)

    @property
    def covariance_diagonal(self):
        return self.var

    @property
    def covariance(self):
        return torch.diag_embed(self.var)

    @property
    def precision(self):
        return torch.diag_embed(1./self.var)

    @property
    def logdet_covariance(self):
        return 2 * torch.log(self.scale).sum(-1)

    @property
    def logdet_precision(self):
        return -2 * torch.log(self.scale).sum(-1)

    @property
    def trace_covariance(self):
        return self.var.sum(-1)

    @property
    def trace_precision(self):
        return (1./self.var).sum(-1)

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (self.var.unsqueeze(-1) * (b ** 2)).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = ((b ** 2)/self.var.unsqueeze(-1)).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def covariance_weighted_transform(self, v: torch.Tensor) -> torch.Tensor:
        """Return z(v) such that ||z(v)||^2 = v^T Σ v for this diagonal covariance Σ.

        For Σ = diag(var), we define z(v) = sqrt(var) ⊙ v.

        Notes:
            This implementation supports the single-output VBLL case (out_dim == 1).
        """
        # v: [..., d]
        if self.loc.dim() != 2:
            raise ValueError(f"Expected weight mean to have shape [out, d], got {self.loc.shape}")
        out_dim, d = self.loc.shape
        if out_dim != 1:
            raise ValueError(
                f"covariance_weighted_transform only supports single-output (out=1), got out={out_dim}"
            )
        if v.shape[-1] != d:
            raise ValueError(f"Expected v last dim {d}, got {v.shape[-1]}")

        # var is [out, d] -> [d]
        sqrt_var = torch.sqrt(torch.clamp(self.var[0], min=0.0))
        return v * sqrt_var

    def __add__(self, inp):
        if isinstance(inp, Normal):
            new_cov =  self.var + inp.var
            return Normal(self.mean + inp.mean, torch.sqrt(torch.clip(new_cov, min = 1e-12)))
        elif isinstance(inp, torch.Tensor):
            return Normal(self.mean + inp, self.scale)
        else:
            raise NotImplementedError('Distribution addition only implemented for diag covs')

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return Normal(self.loc.squeeze(idx), self.scale.squeeze(idx))

class DenseNormal(torch.distributions.MultivariateNormal):
    def __init__(self, loc, cholesky):
        super(DenseNormal, self).__init__(loc, scale_tril=cholesky)

    @property
    def mean(self):
        return self.loc

    @property
    def var(self):
        """Return diagonal variance for unified interface with Normal.

        For Σ = LLᵀ, diag(Σ) = sum of squared rows of L: O(d²) instead of O(d³).
        """
        return (self.scale_tril ** 2).sum(dim=-1)

    @property
    def chol_covariance(self):
        return self.scale_tril

    @property
    def covariance(self):
        return self.scale_tril @ tp(self.scale_tril)

    @property
    def inverse_covariance(self):
        warnings.warn("Direct matrix inverse for dense covariances is O(N^3), consider using eg inverse weighted inner product")
        return tp(torch.linalg.inv(self.scale_tril)) @ torch.linalg.inv(self.scale_tril)

    @property
    def logdet_covariance(self):
        return 2. * torch.diagonal(self.scale_tril, dim1=-2, dim2=-1).log().sum(-1)

    @property
    def trace_covariance(self):
        return (self.scale_tril**2).sum(-1).sum(-1) # compute as frob norm squared

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = ((tp(self.scale_tril) @ b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (torch.linalg.solve(self.scale_tril, b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def covariance_weighted_transform(self, v: torch.Tensor) -> torch.Tensor:
        """Return z(v) such that ||z(v)||^2 = v^T Σ v for Σ parameterized by scale_tril.

        If Σ = S S^T, define z(v) = S^T v.

        Notes:
            Supports the single-output VBLL case (out_dim == 1).
        """
        if self.loc.dim() != 2:
            raise ValueError(f"Expected weight mean to have shape [out, d], got {self.loc.shape}")
        out_dim, d = self.loc.shape
        if out_dim != 1:
            raise ValueError(
                f"covariance_weighted_transform only supports single-output (out=1), got out={out_dim}"
            )
        if v.shape[-1] != d:
            raise ValueError(f"Expected v last dim {d}, got {v.shape[-1]}")

        S = self.scale_tril[0]  # [d, d]
        return (tp(S) @ v.unsqueeze(-1)).squeeze(-1)

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return DenseNormal(self.loc.squeeze(idx), self.scale_tril.squeeze(idx))

class DenseNormalPrec(torch.distributions.MultivariateNormal):
    """A DenseNormal parameterized by the mean and the cholesky decomp of the precision matrix.

    This function also includes a recursive_update function which performs a recursive 
    linear regression update with effecient cholesky factor updates. 
    """
    def __init__(self, loc, cholesky, validate_args=False):
        prec = cholesky @ tp(cholesky)
        super(DenseNormalPrec, self).__init__(loc, precision_matrix=prec, validate_args=validate_args)
        self.tril = cholesky

    @property
    def mean(self):
        return self.loc

    @property
    def var(self):
        """Return diagonal variance for unified interface with Normal."""
        cov = cholesky_inverse(self.tril)
        return torch.diagonal(cov, dim1=-2, dim2=-1)

    @property
    def chol_covariance(self):
        raise NotImplementedError()

    @property
    def covariance(self):
        warnings.warn("Direct matrix inverse for dense covariances is O(N^3), consider using eg inverse weighted inner product")
        return cholesky_inverse(self.tril)

    @property
    def inverse_covariance(self):
        return self.precision_matrix

    @property
    def logdet_covariance(self):
        return -2. * torch.diagonal(self.tril, dim1=-2, dim2=-1).log().sum(-1)

    @property
    def trace_covariance(self):
        cov = cholesky_inverse(self.tril)
        return torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1)

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = (torch.linalg.solve(self.tril, b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        prod = ((tp(self.tril) @ b)**2).sum(-2)
        return prod.squeeze(-1) if reduce_dim else prod

    def covariance_weighted_transform(self, v: torch.Tensor) -> torch.Tensor:
        """Return z(v) such that ||z(v)||^2 = v^T Σ v for Σ = Λ^{-1} with Λ = L L^T.

        If precision Λ = L L^T, then Σ = Λ^{-1} and define z(v) = L^{-1} v.

        Notes:
            Supports the single-output VBLL case (out_dim == 1).
        """
        if self.loc.dim() != 2:
            raise ValueError(f"Expected weight mean to have shape [out, d], got {self.loc.shape}")
        out_dim, d = self.loc.shape
        if out_dim != 1:
            raise ValueError(
                f"covariance_weighted_transform only supports single-output (out=1), got out={out_dim}"
            )
        if v.shape[-1] != d:
            raise ValueError(f"Expected v last dim {d}, got {v.shape[-1]}")

        L = self.tril[0]  # [d, d]
        return torch.linalg.solve_triangular(L, v.unsqueeze(-1), upper=False).squeeze(-1)

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return DenseNormalPrec(self.loc.squeeze(idx), self.tril.squeeze(idx))

    def recursive_update(self, X, y, noise_cov):
        """Perform O(n*d²) recursive Bayesian linear regression update.
        
        Updates the posterior precision and mean given new observations using
        rank-1 Cholesky updates for the precision matrix.
        
        Args:
            X: New feature vectors [n, feat_dim]
            y: New targets [n, out_dim]
            noise_cov: Observation noise variance [out_dim]
            
        Returns:
            new_chol: Updated Cholesky factor of precision [out_dim, feat_dim, feat_dim]
            new_loc: Updated posterior mean [out_dim, feat_dim]
        """
        noise_cov = noise_cov.unsqueeze(-1)  # [out_dim, 1]
        chol = self.tril  # [out_dim, feat_dim, feat_dim]

        # Compute X^T y / noise_var for mean update: [out_dim, feat_dim]
        XTy = (tp(y) @ X) / noise_cov

        # Compute Lambda_old @ mu_old before updating precision
        # Use triangular solves instead of explicit inverse: O(d²) vs O(d³)
        # Lambda = L @ L^T, so Lambda @ mu = L @ (L^T @ mu)
        old_loc = self.loc.unsqueeze(-1)  # [out_dim, feat_dim, 1]
        temp = chol.transpose(-1, -2) @ old_loc  # L^T @ mu
        prec_times_old_loc = chol @ temp  # L @ L^T @ mu = Lambda @ mu

        # Recursively update Cholesky factor with rank-1 updates: O(n * d²)
        for i in range(X.shape[0]):
            x = X[i].unsqueeze(-2) / torch.sqrt(noise_cov)  # [out_dim, feat_dim]
            chol = cholupdate(chol, x)

        # Compute new mean: Lambda_new^{-1} @ (Lambda_old @ mu_old + X^T @ Sigma^{-1} @ y)
        # Using triangular solves instead of cholesky_inverse: O(d²) vs O(d³)
        cov_update = prec_times_old_loc + XTy.unsqueeze(-1)  # [out_dim, feat_dim, 1]
        
        # Solve L @ L^T @ new_loc = cov_update via two triangular solves
        temp = torch.linalg.solve_triangular(chol, cov_update, upper=False)
        new_loc = torch.linalg.solve_triangular(
            chol.transpose(-1, -2), temp, upper=True
        ).squeeze(-1)  # [out_dim, feat_dim]
        
        return chol, new_loc


class LowRankNormal(torch.distributions.LowRankMultivariateNormal):
    def __init__(self, loc, cov_factor, diag):
        super(LowRankNormal, self).__init__(loc, cov_factor=cov_factor, cov_diag=diag)

    @property
    def mean(self):
        return self.loc

    @property
    def var(self):
        """Return diagonal variance for unified interface with Normal."""
        # Diagonal of (cov_factor @ cov_factor^T + diag) is sum of squared rows + diag
        return (self.cov_factor ** 2).sum(-1) + self.cov_diag

    @property
    def chol_covariance(self):
        raise NotImplementedError()

    @property
    def covariance(self):
        return self.cov_factor @ tp(self.cov_factor) + torch.diag_embed(self.cov_diag)

    @property
    def inverse_covariance(self):
        # TODO(jamesharrison): implement via woodbury
        raise NotImplementedError()

    @property
    def logdet_covariance(self):
        # Apply Matrix determinant lemma
        term1 = torch.log(self.cov_diag).sum(-1)
        arg1 = tp(self.cov_factor) @ (self.cov_factor/self.cov_diag.unsqueeze(-1))
        term2 = torch.linalg.det(arg1 + torch.eye(arg1.shape[-1], device=arg1.device, dtype=arg1.dtype)).log()
        return term1 + term2

    @property
    def trace_covariance(self):
        # trace of sum is sum of traces
        trace_diag = self.cov_diag.sum(-1)
        trace_lowrank = (self.cov_factor ** 2).sum(-1).sum(-1)
        return trace_diag + trace_lowrank

    def covariance_weighted_inner_prod(self, b, reduce_dim=True):
        assert b.shape[-1] == 1
        diag_term = (self.cov_diag.unsqueeze(-1) * (b ** 2)).sum(-2)
        factor_term = ((tp(self.cov_factor) @ b) ** 2).sum(-2)
        prod = diag_term + factor_term
        return prod.squeeze(-1) if reduce_dim else prod

    def precision_weighted_inner_prod(self, b, reduce_dim=True):
        raise NotImplementedError()

    def covariance_weighted_transform(self, v: torch.Tensor) -> torch.Tensor:
        """Return z(v) such that ||z(v)||^2 = v^T Σ v for Σ = U U^T + diag(D).

        For Σ = U U^T + D (D diagonal), define the exact embedding:
            z(v) = [ U^T v ; sqrt(D) ⊙ v ]
        so that z(u)^T z(v) = u^T Σ v.

        Notes:
            Supports the single-output VBLL case (out_dim == 1).
        """
        if self.loc.dim() != 2:
            raise ValueError(f"Expected weight mean to have shape [out, d], got {self.loc.shape}")
        out_dim, d = self.loc.shape
        if out_dim != 1:
            raise ValueError(
                f"covariance_weighted_transform only supports single-output (out=1), got out={out_dim}"
            )
        if v.shape[-1] != d:
            raise ValueError(f"Expected v last dim {d}, got {v.shape[-1]}")

        U = self.cov_factor[0]  # [d, r]
        diag = self.cov_diag[0]  # [d]
        # low-rank component: U^T v -> [..., r]
        low = (tp(U) @ v.unsqueeze(-1)).squeeze(-1)
        # diagonal component: sqrt(D) ⊙ v -> [..., d]
        diag_part = v * torch.sqrt(torch.clamp(diag, min=0.0))
        return torch.cat([low, diag_part], dim=-1)

    def __matmul__(self, inp):
        assert inp.shape[-2] == self.loc.shape[-1]
        assert inp.shape[-1] == 1
        new_cov = self.covariance_weighted_inner_prod(inp.unsqueeze(-3), reduce_dim = False)
        return Normal(self.loc @ inp, torch.sqrt(torch.clip(new_cov, min = 1e-12)))

    def squeeze(self, idx):
        return LowRankNormal(self.loc.squeeze(idx), self.cov_factor.squeeze(idx), self.cov_diag.squeeze(idx))


cov_param_dict = {
    'dense': DenseNormal,
    'dense_precision': DenseNormalPrec,
    'diagonal': Normal,
    'lowrank': LowRankNormal
}
