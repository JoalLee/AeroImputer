"""Training, serialization, and probabilistic imputation for AeroImputer."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
import torch
from torch import nn

from .contracts import DataSchema, ModalityInputs
from .data import compute_time_cyclical_features, compute_window_starts, load_modality_frame
from .outputs import _compute_support_diagnostics, trapezoid_position_weights
from .preprocessing import NaNAwareAffineScaler
from .window_aggregation import StreamingWindowAggregator

from .codec import TargetCodec, fit_psd_codec
from .masking import FAMILY_FLOORS, TrainingMasks, family_slices, fit_gap_length_targets, generate_length_matched_mask, window_starts
from .model import AeroImputer, PATCH_HOURS


BUNDLE_VERSION = 1


@dataclass
class TrainConfig:
    window_size: int = 168
    stride: int = 24
    epochs: int = 300
    batch_size: int = 16
    lr: float = 5e-4
    lr_min: float = 1e-5
    weight_decay: float = 0.01
    kl_beta: float = 0.1
    kl_warmup: int = 50
    mask_ratio: float = 0.10
    holdout_seed: int = 74
    seed: int = 42
    device: str = "auto"
    timestamp_col: str = "time"
    time_grid_policy: str = "strict"

    def __post_init__(self):
        if self.window_size < PATCH_HOURS or self.window_size % PATCH_HOURS:
            raise ValueError("window_size must be a positive multiple of 3")
        if not 1 <= self.stride <= self.window_size or min(self.batch_size, self.epochs, self.kl_warmup) < 1:
            raise ValueError("stride, epochs, batch_size, or kl_warmup are outside their valid range")
        if not 0 < self.mask_ratio < 1:
            raise ValueError("mask_ratio must be between 0 and 1")
        if not 0 < self.lr_min <= self.lr or self.weight_decay < 0 or self.kl_beta < 0:
            raise ValueError("invalid optimizer or KL settings")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class InferenceConfig:
    stride: int | None = None
    n_mc_samples: int = 100
    mc_batch_size: int = 8
    interval_lower: float = 0.025
    interval_upper: float = 0.975
    seed: int = 42
    device: str = "auto"

    def __post_init__(self):
        if self.stride is not None and self.stride < 1:
            raise ValueError("stride must be positive")
        if self.n_mc_samples < 2 or self.mc_batch_size < 1:
            raise ValueError("use at least two MC samples and a positive batch size")
        if not 0 < self.interval_lower < self.interval_upper < 1:
            raise ValueError("invalid prediction interval")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def _device(request):
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(request)


def _load(inputs, timestamp_col, policy, expected_schema=None):
    return load_modality_frame(
        inputs, timestamp_col, expected_schema=expected_schema,
        expected_frequency="1h", time_grid_policy=policy,
    )


def _censoring(frame, schema, limits, flags):
    raw = frame[schema.target_cols].to_numpy(dtype=np.float64)
    if np.isinf(raw).any() or (raw < 0).any():
        raise ValueError("target concentrations must be nonnegative and finite or missing")
    chem = schema.chemistry_cols
    limits = dict(limits or {})
    if set(limits) - set(chem):
        raise ValueError("detection limits must name chemistry columns")
    upper = np.array([float(limits[c]) if c in limits else np.nan for c in chem])
    specified = np.array([c in limits for c in chem], dtype=bool)
    if np.any(specified & (~np.isfinite(upper) | (upper <= 0))):
        raise ValueError("detection limits must be positive and finite")
    censored = np.zeros(raw.shape, dtype=bool)
    if flags is None:
        censored[:, :len(chem)] = raw[:, :len(chem)] < upper
    else:
        flags = flags.copy() if isinstance(flags, pd.DataFrame) else pd.read_csv(flags)
        flags = flags.set_index(pd.to_datetime(flags.pop(schema.timestamp_col)))
        if flags.index.has_duplicates or set(flags.columns) - set(limits):
            raise ValueError("censor flags require unique timestamps and configured chemistry columns")
        if not flags.index.isin(frame.index).all():
            raise ValueError("censor flag timestamps must be present in the input timeline")
        flags = flags.reindex(frame.index).fillna(False)
        if not flags.isin([0, 1, True, False]).to_numpy().all():
            raise ValueError("censor flags must be boolean or 0/1")
        for col in flags:
            censored[:, chem.index(col)] = flags[col].to_numpy(dtype=bool)
        if np.any(censored & ~np.isfinite(raw)):
            raise ValueError("censor flags require a finite placeholder in the input")
    return raw, censored, upper


def _tobit(values, count, upper, initial):
    """Fit a normal to point measurements and left-censored counts in log space."""
    if not count or len(values) < 2 or np.ptp(values) <= 1e-8:
        return initial

    def nll(params):
        mean, log_scale = params
        scale = np.exp(log_scale)
        return (len(values) * log_scale + 0.5 * np.square((values - mean) / scale).sum()
                - count * log_ndtr((upper - mean) / scale))

    mean, scale = initial
    starts = [(mean, scale), (upper, 2 * scale), (mean - scale, scale)]
    fits = [minimize(nll, [loc, np.log(sd)], method="L-BFGS-B") for loc, sd in starts]
    valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not valid:
        raise ValueError("censored-normal scaler fit did not converge")
    best = min(valid, key=lambda fit: fit.fun)
    return float(best.x[0]), float(np.exp(best.x[1]))


class TargetSpace(nn.Module):
    """Maps observed spectra to tokens and decodes predicted PSD coefficients."""

    def __init__(self, codec, center, scale):
        super().__init__()
        self.codec = codec
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        n_codes = codec.n_tokens if codec is not None else 0
        if self.center.shape != (n_codes,) or self.scale.shape != (n_codes,):
            raise ValueError("PSD codec requires one center and scale per token")
        if not torch.isfinite(self.center).all() or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("PSD coefficient centers and scales must be finite and scales positive")

    def encode(self, values, n_chem):
        if self.codec is None:
            return values
        psd = values[..., n_chem:]
        codes, _ = self.codec.encode(psd, torch.ones_like(psd))
        return torch.cat((values[..., :n_chem], (codes - self.center) / self.scale), dim=-1)

    def psd_values(self, codes):
        if self.codec is None:
            return codes
        return self.codec.decode(codes * self.scale + self.center)

    def psd_error(self, errors):
        if self.codec is None:
            return errors
        return self.codec.decode_delta(errors * self.scale)

    def masks(self, visible, query, censored, n_chem):
        if self.codec is None:
            return visible, query, censored
        width = self.codec.n_tokens
        psd_visible = visible[..., n_chem:].all(-1, keepdim=True)
        psd_query = query[..., n_chem:].all(-1, keepdim=True)
        psd_flags = torch.zeros_like(psd_visible).expand(*psd_visible.shape[:-1], width)
        return (
            torch.cat((visible[..., :n_chem], psd_visible.expand_as(psd_flags)), dim=-1),
            torch.cat((query[..., :n_chem], psd_query.expand_as(psd_flags)), dim=-1),
            torch.cat((censored[..., :n_chem], psd_flags), dim=-1),
        )

    def metadata(self):
        return {
            "basis": self.codec.basis.tolist() if self.codec is not None else [],
            "weights": self.codec.weights.tolist() if self.codec is not None else [],
            "mean_shape": self.codec.mean_shape.tolist() if self.codec is not None else [],
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_metadata(cls, metadata):
        codec = None
        if metadata["weights"]:
            codec = TargetCodec(metadata["basis"], metadata["weights"], metadata["mean_shape"], fitted=True)
        return cls(codec, metadata["center"], metadata["scale"])


def _fit_space(scaled, visible, schema):
    n_chem = len(schema.chemistry_cols)
    n_bins = len(schema.psd_cols)
    if n_bins <= 1:
        return TargetSpace(None, [], []), 0
    whole = visible[:, n_chem:].all(axis=1)
    spectra = scaled[whole, n_chem:]
    if not len(spectra):
        raise ValueError("fitting the PSD codec requires whole spectra outside the evaluation mask")
    if n_bins <= 4:
        log_bins = np.log10(schema.psd_diameters_nm)
        weights = np.gradient(log_bins)
        level = spectra @ (weights / weights.sum())
        codec = TargetCodec(np.eye(n_bins), weights, (spectra - level[:, None]).mean(0))
    else:
        codec = fit_psd_codec(spectra, schema.psd_diameters_nm, min(32, n_bins - 1))
    codes, _ = codec.encode(torch.as_tensor(spectra, dtype=torch.float32),
                            torch.ones(spectra.shape, dtype=torch.float32))
    scale = codes.std(0).clamp_min(1e-6) if len(spectra) > 1 else torch.ones(codes.shape[1])
    return TargetSpace(codec, codes.mean(0), scale), len(spectra)


def _make_model(schema, space):
    n_psd = len(schema.psd_cols)
    return AeroImputer(len(schema.chemistry_cols), n_psd, len(schema.meteorology_cols),
                       space.codec.n_tokens if space.codec is not None else n_psd)


def _tensors(arrays, device):
    return tuple(
        torch.as_tensor(a if a.flags.writeable else a.copy(),
                        dtype=torch.bool if a.dtype == bool else torch.float32, device=device)
        for a in arrays
    )


def _holdout(observed, schema, config, supplied):
    n_chem = len(schema.chemistry_cols)
    if supplied is not None:
        mask = np.load(supplied, allow_pickle=False) if isinstance(supplied, (str, Path)) else np.asarray(supplied)
        if mask.dtype != bool or mask.shape != observed.shape or np.any(mask & ~observed):
            raise ValueError("holdout mask must be boolean and select only present cells in schema order")
        if schema.psd_cols and np.any(mask[:, n_chem:].any(1) != mask[:, n_chem:].all(1)):
            raise ValueError("holdout PSD rows must select the entire spectrum")
        return mask
    targets = fit_gap_length_targets(observed, n_chem)
    return generate_length_matched_mask(observed, targets, n_chem, config.mask_ratio, config.holdout_seed)[0]


def _reconstruction(decoded, target, mask, censored, lower, upper, space, n_chem):
    losses = []
    chem = mask[..., :n_chem]
    if chem.any():
        mean = decoded.chem[chem]
        logvar = decoded.chem_logvar[chem]
        error = mean - target[..., :n_chem][chem]
        point = 0.5 * (logvar + error.square() * torch.exp(-logvar))
        below = censored[..., :n_chem][chem]
        if below.any():
            _, _, cols = chem.nonzero(as_tuple=True)
            cols = cols[below]
            inv_sd = torch.exp(-0.5 * logvar[below])
            hi = torch.special.log_ndtr((upper[cols] - mean[below]) * inv_sd)
            lo = torch.special.log_ndtr((lower[cols] - mean[below]) * inv_sd)
            interval = hi + torch.log(-torch.expm1((lo - hi).clamp(max=-1e-6)))
            point = point.masked_scatter(below, -interval)
        losses.append(point.mean())
    psd = mask[..., n_chem:]
    if psd.shape[-1] and psd.any():
        rows = psd.all(dim=-1)
        error = space.psd_error((decoded.psd - target[..., n_chem:])[rows]).square()
        logvar = decoded.psd_logvar[rows]
        detached_nll = 0.5 * (logvar + error.detach() * torch.exp(-logvar))
        losses.append(error.mean() + detached_nll.mean())
    return torch.stack(losses).mean() if losses else decoded.chem.new_zeros(())


def _training_starts(base_starts, eligible, visible, n_chem, config, epoch):
    """Jitter aligned starts while preserving the available support floors."""
    window = config.window_size
    last = len(visible) - window
    accepted = np.ones(last + 1, dtype=bool)
    for family, section in family_slices(visible.shape[1], n_chem).items():
        if visible[:, section].shape[1] == 0:
            continue
        coverage = []
        for mask in (eligible, visible):
            total = np.r_[0.0, np.cumsum(mask[:, section].mean(axis=1))]
            coverage.append((total[window:] - total[:-window]) / window)
        floor = FAMILY_FLOORS[family]
        accepted &= ~((coverage[0] >= floor) & (coverage[1] < floor))
    rng = np.random.default_rng([config.seed, epoch])
    offsets = rng.integers(0, 24, size=len(base_starts))
    shifted = np.minimum(np.asarray(base_starts) + offsets, last)
    return np.where(accepted[shifted], shifted, base_starts)


def _save(bundle, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(bundle, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def fit_multimodal(chemistry=None, psd=None, meteorology=None, *, output, config=None,
                   detection_limits=None, censor_flags=None, holdout_mask=None):
    """Train the thesis architecture on hourly modality CSVs or DataFrames."""
    if isinstance(config, (str, Path)):
        config = TrainConfig.from_json(config)
    config = TrainConfig(**config) if isinstance(config, dict) else config or TrainConfig()
    inputs = ModalityInputs(chemistry=chemistry, psd=psd, meteorology=meteorology)
    frame, schema = _load(inputs, config.timestamp_col, config.time_grid_policy)
    raw, censored, upper = _censoring(frame, schema, detection_limits, censor_flags)
    observed = np.isfinite(raw)
    n_chem = len(schema.chemistry_cols)
    fixed = _holdout(observed, schema, config, holdout_mask)
    eligible = observed & ~fixed
    model_values = np.log1p(raw)
    upper_log = np.log1p(upper)
    visible_points = eligible & ~censored
    scaler = NaNAwareAffineScaler().fit(np.where(visible_points, model_values, np.nan))
    for j in np.flatnonzero((eligible & censored).any(0)):
        center, scale = _tobit(model_values[visible_points[:, j], j],
                               int((eligible & censored)[:, j].sum()), upper_log[j],
                               (scaler.center_[j], scaler.scale_[j]))
        scaler.center_[j], scaler.scale_[j] = center, scale
    model_values[:, :n_chem] = np.where(censored[:, :n_chem], upper_log, model_values[:, :n_chem])
    scaled = scaler.transform(model_values)
    early = window_starts(len(raw), config.window_size, config.stride)
    if not early:
        raise ValueError(f"training needs at least {config.window_size} hourly rows")
    space, spectra = _fit_space(scaled, eligible, schema)
    aux_raw = frame[schema.meteorology_cols].to_numpy(dtype=np.float64)
    if np.isinf(aux_raw).any():
        raise ValueError("meteorology must be finite or missing")
    aux_scaler = NaNAwareAffineScaler().fit(aux_raw)
    aux = aux_scaler.transform(aux_raw)
    time = compute_time_cyclical_features(frame.index).to_numpy()
    lower = -scaler.center_[:n_chem] / scaler.scale_[:n_chem]
    upper_scaled = (upper_log - scaler.center_[:n_chem]) / scaler.scale_[:n_chem]
    device = _device(config.device)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    space = space.to(device)
    model = _make_model(schema, space).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs, eta_min=config.lr_min)
    protocol = TrainingMasks(n_chem, observed, fixed, config.window_size, config.stride, config.mask_ratio)
    counts = np.zeros(raw.shape, dtype=np.int32)
    history = []
    hours = np.arange(config.window_size)
    lo, hi = _tensors((lower, upper_scaled), device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(config.epochs):
        hidden, _ = protocol.training_mask(epoch)
        supervised = hidden & (counts < 30)
        counts += supervised
        visible = eligible & ~hidden
        starts = _training_starts(early, eligible, visible, n_chem, config, epoch)
        starts = np.asarray(starts)[rng.permutation(len(starts))]
        beta = config.kl_beta * min(1.0, (epoch + 1) / config.kl_warmup)
        losses = []
        for offset in range(0, len(starts), config.batch_size):
            idx = starts[offset:offset + config.batch_size, None] + hours
            x, vis, query, mit, flags, a, t = _tensors(
                (scaled[idx], visible[idx], hidden[idx], supervised[idx], censored[idx], aux[idx], time[idx]), device
            )
            v, q, c = space.masks(vis, query, flags, n_chem)
            _, mit, _ = space.masks(vis, mit, flags, n_chem)
            if not mit.any():
                continue
            codes = space.encode(x, n_chem)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                decoded, z_mean, z_logvar = model(codes, v, q, c, a, t)
            loss = _reconstruction(decoded, codes, mit, c, lo, hi, space, n_chem)
            loss = loss + _reconstruction(decoded, codes, v, c, lo, hi, space, n_chem)
            loss = loss + beta * 0.5 * (z_mean.square() + z_logvar.exp() - z_logvar - 1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        if not losses and not history:
            raise ValueError("no supervised training gaps could be drawn; check record length and observation coverage")
        history.append(float(np.mean(losses)) if losses else None)
        scheduler.step()
    bundle = {
        "format": "aeroimputer", "bundle_version": BUNDLE_VERSION, "architecture": "f4ae_vae",
        "data_schema": schema.to_dict(), "training_config": asdict(config),
        "state_dict": {name: value.cpu() for name, value in model.state_dict().items()},
        "target_scaler": scaler.to_dict(), "aux_scaler": aux_scaler.to_dict(),
        "psd_codec": space.metadata(),
        "detection_limits": {key: float(value) for key, value in (detection_limits or {}).items()},
        "parameters": sum(p.numel() for p in model.parameters()), "codec_fit_spectra": spectra,
        "heldout_cells": int(fixed.sum()), "training_loss": history,
    }
    _save(bundle, output)
    return bundle


def load_bundle(bundle):
    """Load and validate an AeroImputer checkpoint."""
    if isinstance(bundle, (str, os.PathLike)):
        bundle = torch.load(bundle, map_location="cpu", weights_only=True)
    if (not isinstance(bundle, dict) or bundle.get("format") != "aeroimputer"
            or bundle.get("bundle_version") != BUNDLE_VERSION
            or bundle.get("architecture") != "f4ae_vae"):
        raise ValueError("expected an AeroImputer F4ae-VAE bundle")
    required = {"data_schema", "training_config", "state_dict", "target_scaler", "aux_scaler",
                "psd_codec", "detection_limits", "parameters", "codec_fit_spectra", "heldout_cells"}
    if missing := required - bundle.keys():
        raise ValueError(f"AeroImputer bundle is missing {sorted(missing)}")
    return bundle


def inspect_bundle(bundle):
    bundle = load_bundle(bundle)
    keys = ("format", "bundle_version", "architecture", "data_schema", "training_config",
            "parameters", "codec_fit_spectra", "heldout_cells")
    return {key: bundle[key] for key in keys}


def _prediction_draws(model, space, values, visible, query, flags, aux, time, lower, config, generator):
    n_chem = model.n_chem
    values = space.encode(values, n_chem)
    visible, query, flags = space.masks(visible, query, flags, n_chem)
    use_bf16 = values.device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        mean, logvar = model.encode(values, visible, query, flags, aux, time)
    sigma = (0.5 * logvar).exp()
    draws = []
    for start in range(0, config.n_mc_samples, config.mc_batch_size):
        count = min(config.mc_batch_size, config.n_mc_samples - start)
        noise = torch.randn((count, *mean.shape[1:]), device=generator.device, generator=generator).to(mean.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            decoded = model.decode(mean + sigma * noise, aux.expand(count, -1, -1), time.expand(count, -1, -1))
        chem_noise = torch.randn(decoded.chem.shape, device=generator.device, generator=generator).to(mean.device)
        psd_noise = torch.randn(decoded.psd_logvar.shape, device=generator.device, generator=generator).to(mean.device)
        chem = decoded.chem + (0.5 * decoded.chem_logvar).exp() * chem_noise
        chem = torch.maximum(chem, lower)
        psd = space.psd_values(decoded.psd) + (0.5 * decoded.psd_logvar).exp() * psd_noise
        draws.append(torch.cat((chem, psd), dim=-1).cpu().numpy())
    return np.concatenate(draws, axis=0)


def _query_mask(raw, query_mask):
    present = np.isfinite(raw)
    if query_mask is None:
        return present, ~present
    if isinstance(query_mask, (str, Path)):
        query_mask = np.load(query_mask, allow_pickle=False)
    query = np.asarray(query_mask)
    if query.dtype != bool or query.shape != raw.shape:
        raise ValueError("query mask must be boolean with shape [hours, targets] in schema order")
    return present & ~query, query


@torch.inference_mode()
def impute_multimodal(chemistry=None, psd=None, meteorology=None, *, bundle,
                      output=None, config=None, censor_flags=None, query_mask=None):
    """Fill missing cells. Explicit queries also hide any supplied values in those cells."""
    bundle = load_bundle(bundle)
    if isinstance(config, (str, Path)):
        config = InferenceConfig.from_json(config)
    config = InferenceConfig(**config) if isinstance(config, dict) else config or InferenceConfig()
    schema = DataSchema.from_dict(bundle["data_schema"])
    inputs = ModalityInputs(chemistry=chemistry, psd=psd, meteorology=meteorology)
    frame, _ = _load(inputs, schema.timestamp_col, schema.time_grid_policy, expected_schema=schema)
    raw, censored, upper = _censoring(frame, schema, bundle["detection_limits"], censor_flags)
    visible, query = _query_mask(raw, query_mask)
    # Returned detections remain measurements, while reported non-detects
    # receive summaries constrained by the interval in which they were observed.
    measured = visible & ~censored
    n_rows, n_features = raw.shape
    n_chem = len(schema.chemistry_cols)
    if query_mask is None and schema.psd_cols:
        query[:, n_chem:] = ~visible[:, n_chem:].all(axis=1, keepdims=True)
    scaler = NaNAwareAffineScaler.from_dict(bundle["target_scaler"])
    aux_scaler = NaNAwareAffineScaler.from_dict(bundle["aux_scaler"])
    values = np.where(visible, raw, np.nan)
    values[:, :n_chem] = np.where(censored[:, :n_chem] & visible[:, :n_chem], upper, values[:, :n_chem])
    values = scaler.transform(np.log1p(values))
    aux_raw = frame[schema.meteorology_cols].to_numpy(dtype=np.float64)
    if np.isinf(aux_raw).any():
        raise ValueError("meteorology must be finite or missing")
    aux = aux_scaler.transform(aux_raw)
    time = compute_time_cyclical_features(frame.index).to_numpy()
    window = int(bundle["training_config"]["window_size"])
    stride = config.stride if config.stride is not None else window
    if stride > window:
        raise ValueError("inference stride must not exceed the model window size")
    # Retain the trained geometry even for a short inference record. Padded
    # cells are unavailable, never queries, observations, or output rows.
    padded_size = max(window, n_rows)
    key_arrays = (values, visible, query, censored, aux, time)
    if padded_size > n_rows:
        key_arrays = tuple(np.pad(array, ((0, padded_size - n_rows), (0, 0))) for array in key_arrays)
    device = _device(config.device)
    space = TargetSpace.from_metadata(bundle["psd_codec"]).to(device)
    model = _make_model(schema, space).to(device).eval()
    model.load_state_dict(bundle["state_dict"], strict=True)
    generator = torch.Generator(device=device if device.type != "mps" else "cpu").manual_seed(config.seed)
    lo, hi = config.interval_lower, config.interval_upper
    weights = trapezoid_position_weights(window)
    aggregate = StreamingWindowAggregator(
        total_length=padded_size, window_size=window, n_features=n_features,
        position_weights=weights, quantiles=(lo, hi),
    )
    lower = torch.as_tensor(-scaler.center_[:n_chem] / scaler.scale_[:n_chem],
                            dtype=torch.float32, device=device)
    starts = compute_window_starts(padded_size, window, stride)
    limit_full = np.r_[upper, np.full(n_features - n_chem, np.nan)]
    bounded = censored & visible
    p_mass = np.zeros((padded_size, n_features))
    p_weights = np.zeros(padded_size)
    for first in starts:
        stop = first + window
        parts = _tensors(tuple(array[None, first:stop] for array in key_arrays), device)
        draws = _prediction_draws(model, space, *parts, lower, config, generator)
        draws = np.expm1(scaler.inverse_transform(draws))
        stop_real = min(stop, n_rows)
        length = stop_real - first
        p_mass[first:stop_real] += (draws[:, :length] <= limit_full).mean(0) * weights[:length, None]
        p_weights[first:stop] += weights
        draws[:, :length] = np.where(
            bounded[first:stop_real], np.minimum(draws[:, :length], limit_full), draws[:, :length],
        )
        draws[:, :length] = np.where(measured[first:stop_real], raw[first:stop_real], draws[:, :length])
        aggregate.add(first, draws)
    stats = aggregate.finish()
    mean = stats["mean"][:n_rows]
    std = np.sqrt(stats["variance"][:n_rows])
    lower_quantile, upper_quantile = (stats["quantiles"][q][:n_rows] for q in (lo, hi))
    # Force exact measured values and zero uncertainty even after summing floats.
    for summary in (mean, lower_quantile, upper_quantile):
        np.copyto(summary, raw, where=measured)
    std[measured] = 0
    p_below = np.divide(p_mass[:n_rows], p_weights[:n_rows, None])
    p_below[:, ~np.isfinite(limit_full)] = np.nan
    p_below[measured] = np.nan
    support = _compute_support_diagnostics(visible)
    states = np.select([measured, bounded], ["observed", "censored"], default="missing")
    frames = []
    for j, feature in enumerate(schema.target_cols):
        frames.append(pd.DataFrame({
            "timestamp": frame.index, "feature": feature,
            "observed": np.where(visible[:, j], raw[:, j], np.nan),
            "observation_state": states[:, j], "detection_limit": limit_full[j],
            "p_below_limit": p_below[:, j], "is_imputed": ~measured[:, j],
            "overlap_window_count": stats["overlap_count"][:n_rows],
            "raw_sample_count": stats["sample_count"][:n_rows],
            "effective_sample_size": stats["effective_sample_size"][:n_rows],
            "imputed_mean": mean[:, j], "imputed_std": std[:, j],
            "q_lower": lower_quantile[:, j], "q_upper": upper_quantile[:, j],
            "interval_lower": lo, "interval_upper": hi,
            **{name: values[:, j] for name, values in support.items()},
        }))
    result = pd.concat(frames, ignore_index=True)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False)
    return result


def validate_multimodal_data(chemistry=None, psd=None, meteorology=None, *, timestamp_col="time",
                             time_grid_policy="strict", bundle=None):
    schema = DataSchema.from_dict(load_bundle(bundle)["data_schema"]) if bundle is not None else None
    if schema is not None:
        timestamp_col = schema.timestamp_col
    inputs = ModalityInputs(chemistry=chemistry, psd=psd, meteorology=meteorology)
    frame, schema = _load(inputs, timestamp_col, time_grid_policy, expected_schema=schema)
    _censoring(frame, schema, None, None)
    if np.isinf(frame[schema.meteorology_cols].to_numpy(dtype=np.float64)).any():
        raise ValueError("meteorology must be finite or missing")
    return {"valid": True, "rows": len(frame), "data_schema": schema.to_dict(),
            "missing_fraction": frame.isna().mean().to_dict()}
