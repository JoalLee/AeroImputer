"""Frozen level and shape representation for PSD spectra."""
from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import Tensor, nn


class TargetCodec(nn.Module):
    """Encode PSD spectra to a level and K coefficients. Buffers, never trained."""

    def __init__(self, basis, weights, mean_shape, *, fitted=False):
        super().__init__()
        basis = np.asarray(basis, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        mean_shape = np.asarray(mean_shape, dtype=np.float64)
        n_bins, _ = basis.shape
        if weights.shape != (n_bins,) or mean_shape.shape != (n_bins,):
            raise ValueError("basis, weights and mean_shape must agree on the bin count")
        if not all(np.isfinite(a).all() for a in (basis, weights, mean_shape)) or np.any(weights <= 0):
            raise ValueError("PSD codec arrays must be finite and quadrature weights positive")
        if not fitted:
            weights = weights / weights.sum()
            # The splines contain the constant direction, which is handled by
            # the weighted level rather than by the shape coefficients.
            basis = basis - np.outer(np.ones(n_bins), weights @ basis)
            left, singular, _ = np.linalg.svd(basis, full_matrices=False)
            basis = left[:, singular > singular.max() * 1e-8]
        self.register_buffer("basis", torch.as_tensor(basis, dtype=torch.float32))
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))
        self.register_buffer("mean_shape", torch.as_tensor(mean_shape, dtype=torch.float32))
        self.n_bins, self.code_dim = basis.shape

    @property
    def n_tokens(self) -> int:
        return 1 + self.code_dim

    def encode(self, psd: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """[B, T, n_bins] -> codes [B, T, 1 + K] and a per-token mask.

        A partly observed spectrum is not projected into the encoder's basis.
        """
        if psd.shape[-1] != self.n_bins:
            raise ValueError(f"expected {self.n_bins} bins, got {psd.shape[-1]}")
        whole = mask.min(dim=-1, keepdim=True).values                    # [B, T, 1]
        values = psd * mask
        level = values @ self.weights
        shape = (psd - level.unsqueeze(-1) - self.mean_shape)
        codes = torch.cat([level.unsqueeze(-1), shape @ self.basis], dim=-1)
        return codes * whole, whole.expand(*codes.shape).contiguous()

    def decode(self, codes: Tensor) -> Tensor:
        """Decode an absolute level/shape state, including the fitted mean shape."""
        level, coefficients = codes[..., :1], codes[..., 1:]
        return level + self.mean_shape + coefficients @ self.basis.T

    def decode_delta(self, delta_codes: Tensor) -> Tensor:
        """Map coefficient residuals to bins without adding the fitted mean."""
        if delta_codes.shape[-1] != self.n_tokens:
            raise ValueError(f"expected {self.n_tokens} delta codes, got {delta_codes.shape[-1]}")
        level, coefficients = delta_codes[..., :1], delta_codes[..., 1:]
        return level + coefficients @ self.basis.T


def _bspline_basis(u: np.ndarray, k: int, inner_knots: np.ndarray | None = None) -> np.ndarray:
    """k + 1 cubic B-splines on u in [0, 1]; the codec drops the constant later."""
    n_funcs, degree = k + 1, 3
    if inner_knots is None:
        inner_knots = np.linspace(0.0, 1.0, n_funcs - degree + 1)
    knots = np.r_[[0.0] * degree, inner_knots, [1.0] * degree]
    eye = np.eye(n_funcs)
    return np.stack([BSpline(knots, eye[i], degree, extrapolate=False)(u) for i in range(n_funcs)], 1)


def _curvature_knots(u: np.ndarray, spectra: np.ndarray, k: int) -> np.ndarray:
    """Interior knots at quantiles of the mean |second difference| along u:
    denser where the spectra actually bend."""
    n_funcs, degree = k + 1, 3
    curvature = np.abs(np.diff(spectra, n=2, axis=1)).mean(0)
    density = np.r_[curvature[0], curvature, curvature[-1]]
    density = density + 0.1 * density.max()                  # keep some knots everywhere
    if not density.any():
        return np.linspace(0.0, 1.0, n_funcs - degree + 1)
    cdf = np.cumsum(density)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    knots = np.interp(np.linspace(0.0, 1.0, n_funcs - degree + 1), cdf, u)
    knots[0], knots[-1] = 0.0, 1.0
    return np.maximum.accumulate(knots)


def fit_psd_codec(spectra: np.ndarray, diameters_nm: np.ndarray, code_dim: int) -> TargetCodec:
    """Fit curvature-adaptive cubic splines to whole standardized log spectra."""
    spectra = np.asarray(spectra, dtype=np.float64)
    log_d = np.log10(np.asarray(diameters_nm, dtype=np.float64))
    weights = np.gradient(log_d)
    u = (log_d - log_d[0]) / (log_d[-1] - log_d[0])
    level = spectra @ (weights / weights.sum())
    shape = spectra - level[:, None]
    knots = _curvature_knots(u, spectra, code_dim)
    codec = TargetCodec(_bspline_basis(u, code_dim, knots), weights, shape.mean(0))
    if codec.code_dim != code_dim:
        raise ValueError(f"PSD basis has rank {codec.code_dim}; expected {code_dim}")
    return codec
