"""Source-only utilities for training the original Graph-Temporal VAE."""

import numpy as np
import torch
from torch.utils.data import Dataset

from aeroimputer.data import *
from aeroimputer.data import _resolve_time_grid


def chronological_split_index(n, val_fraction):
    val_fraction = min(max(val_fraction, 0.0), 0.9)
    return int(round(n * (1 - val_fraction)))


def make_condition(aux, aux_observed=None, use_mask_channel=True):
    """Build the conditioning channels consumed by the public model adapter.

    Auxiliary values are zero-filled after scaling, but their observedness is
    retained in a separate channel.  This prevents a missing auxiliary value
    from being confused with a genuine scaled zero and keeps the target mask
    independent from auxiliary availability.
    """
    aux = np.asarray(aux, dtype=np.float32)
    if aux.ndim != 2:
        raise ValueError(f"aux must be a 2-D array, got shape {aux.shape}")
    values = np.nan_to_num(aux, nan=0.0).astype(np.float32, copy=False)
    if not use_mask_channel:
        return values
    if aux_observed is None:
        aux_observed = ~np.isnan(aux)
    aux_observed = np.asarray(aux_observed, dtype=bool)
    if aux_observed.shape != values.shape:
        raise ValueError(
            f"aux_observed shape {aux_observed.shape} does not match aux shape {values.shape}"
        )
    return np.concatenate([values, aux_observed.astype(np.float32)], axis=-1)


def _empirical_gap_durations(observed_mask):
    """Real contiguous-missing run lengths (in rows), pooled across columns.

    Sensor dropouts are heavy-tailed and right-skewed (many short blips, a
    few long outages) -- no Normal(mean, std) draw can match that shape.
    Bootstrapping straight from the real run lengths sidesteps picking a
    single summary statistic entirely. Returns an empty array when the
    column set has no missing runs (e.g. synthetic all-observed data), so
    callers can fall back to the parametric draw.
    """
    observed_mask = np.asarray(observed_mask, dtype=bool)
    durations = []
    for col in range(observed_mask.shape[1]):
        missing = (~observed_mask[:, col]).astype(np.int8)
        if not missing.any():
            continue
        edges = np.diff(np.concatenate(([0], missing, [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        durations.extend((ends - starts).tolist())
    return np.asarray(durations, dtype=np.int64)


def _sample_block_bounds(
    length, rng, mean_duration, std_duration, min_duration, max_duration,
    duration_pool=None,
):
    if length <= 0:
        return 0, 0
    if duration_pool is not None and len(duration_pool):
        duration = int(rng.choice(duration_pool))
    elif std_duration:
        duration = int(round(rng.normal(mean_duration, std_duration)))
    else:
        duration = int(mean_duration)
    duration = max(int(min_duration), min(int(max_duration), duration, length))
    start = int(rng.integers(0, length - duration + 1))
    return start, duration


def _sample_block_mask(
    length, rng, mean_duration, std_duration, min_duration, max_duration,
    duration_pool=None,
):
    if length <= 0:
        return np.zeros(0, dtype=bool)
    start, duration = _sample_block_bounds(
        length, rng, mean_duration, std_duration, min_duration, max_duration,
        duration_pool=duration_pool,
    )
    mask = np.zeros(length, dtype=bool)
    mask[start:start + duration] = True
    return mask


def sample_dynamic_heldout_mask(observed_mask, config=None, seed=0, rng=None):
    """Sample a contiguous, observation-intersected held-out mask.

    The public adapter uses the same shape of masking protocol as the
    research trainer: PSD-like targets share time blocks, while chemistry-like
    targets receive feature-specific blocks.  The returned mask never marks a
    genuinely missing target as held out.
    """
    observed_mask = np.asarray(observed_mask, dtype=bool)
    if observed_mask.ndim != 2:
        raise ValueError(f"observed_mask must be 2-D, got shape {observed_mask.shape}")
    config = dict(config or {})
    rng = rng or np.random.default_rng(seed)
    target_ratio = float(config.get("target_ratio", 0.10))
    if target_ratio <= 0 or not observed_mask.any():
        return np.zeros_like(observed_mask, dtype=bool)

    window_size, n_features = observed_mask.shape
    mean_duration = float(config.get("mean_duration", 48))
    std_duration = float(config.get("std_duration", 24))
    min_duration = max(1, int(config.get("min_duration", 3)))
    max_duration = max(min_duration, int(config.get("max_duration", 168)))
    n_chem = min(max(0, int(config.get("n_chem", 0))), n_features)
    if config.get("mode", "block") == "legacy":
        heldout = np.zeros_like(observed_mask, dtype=bool)
        n_psd = n_features - n_chem
        max_psd_blocks = max(0, int(config.get("legacy_psd_blocks", 6)))
        max_chem_blocks = max(0, int(config.get("legacy_chem_blocks", 8)))
        psd_max_len = max(1, int(window_size * 0.15))
        chem_max_len = max(1, int(window_size * 0.10))

        if n_psd > 0:
            for _ in range(max_psd_blocks):
                start = int(rng.integers(0, max(1, window_size)))
                length = int(rng.integers(1, psd_max_len + 1))
                end = min(window_size, start + length)
                heldout[start:end, n_chem:] |= observed_mask[start:end, n_chem:]

        if n_chem > 0:
            for _ in range(max_chem_blocks):
                start = int(rng.integers(0, max(1, window_size)))
                length = int(rng.integers(1, chem_max_len + 1))
                end = min(window_size, start + length)
                feature = int(rng.integers(0, n_chem))
                heldout[start:end, feature] |= observed_mask[start:end, feature]

        random_prob = float(config.get("random_point_drop_prob", 0.04))
        if random_prob > 0:
            heldout |= (rng.random(observed_mask.shape) < random_prob) & observed_mask
        return heldout

    chem_blocks = max(1, int(config.get("chem_blocks", 1)))
    psd_blocks = max(1, int(config.get("psd_blocks", 1)))
    expected_block_fraction = max(mean_duration / max(window_size, 1), 1e-6)
    default_block_prob = min(1.0, target_ratio / expected_block_fraction)
    chem_block_prob = float(config.get("chem_block_prob", default_block_prob / chem_blocks))
    psd_block_prob = float(config.get("psd_block_prob", default_block_prob / psd_blocks))

    heldout = np.zeros_like(observed_mask, dtype=bool)

    use_empirical_duration = config.get("duration_source") == "empirical"

    def add_block(columns, count, per_feature, block_prob):
        nonlocal heldout
        if len(columns) == 0:
            return
        duration_pool = (
            _empirical_gap_durations(observed_mask[:, columns])
            if use_empirical_duration else None
        )
        for _ in range(count):
            if rng.random() >= min(max(block_prob, 0.0), 1.0):
                continue
            time_mask = _sample_block_mask(
                window_size, rng, mean_duration, std_duration,
                min_duration, max_duration, duration_pool=duration_pool,
            )
            if per_feature:
                for col in columns:
                    heldout[:, col] |= time_mask & observed_mask[:, col]
            else:
                heldout[:, columns] |= time_mask[:, None] & observed_mask[:, columns]

    # This modality split mirrors the research protocol.  If n_chem=0, all
    # targets use the full-spectrum path, which is the safe generic default.
    add_block(np.arange(n_chem), chem_blocks, per_feature=True, block_prob=chem_block_prob)
    add_block(
        np.arange(n_chem, n_features), psd_blocks,
        per_feature=False, block_prob=psd_block_prob,
    )

    # On very short or sparse windows a sampled block can miss all observed
    # points. Validation uses ensure_nonempty so its selection metric is
    # defined; training may legitimately have no block on a given window.
    if config.get("ensure_nonempty", False) and heldout.sum() == 0:
        observed_positions = np.argwhere(observed_mask)
        if len(observed_positions):
            row, col = observed_positions[int(rng.integers(len(observed_positions)))]
            heldout[row, col] = True
    return heldout


def sample_block_heldout_mask_to_ratio(
    observed_mask, config=None, seed=0, rng=None, row_weights=None
):
    """Fill block masks to a cell quota independently for Chem and PSD.

    This sampler operates on a complete timeline. It keeps drawing contiguous
    time blocks until each target family reaches the requested fraction of
    eligible observed cells. The last block may be shortened to limit quota
    overshoot. Optional row weights let dynamic training target the effective
    number of overlapping-window occurrences rather than only unique cells.
    """
    observed_mask = np.asarray(observed_mask, dtype=bool)
    if observed_mask.ndim != 2:
        raise ValueError(f"observed_mask must be 2-D, got shape {observed_mask.shape}")
    config = dict(config or {})
    rng = rng or np.random.default_rng(seed)
    target_ratio = float(config.get("target_ratio", 0.10))
    if not 0 <= target_ratio <= 1:
        raise ValueError("target_ratio must be in [0, 1]")
    if target_ratio <= 0 or not observed_mask.any():
        return np.zeros_like(observed_mask, dtype=bool)
    if target_ratio >= 1:
        return observed_mask.copy()

    length, n_features = observed_mask.shape
    if row_weights is None:
        row_weights = np.ones(length, dtype=np.float64)
    else:
        row_weights = np.asarray(row_weights, dtype=np.float64)
        if row_weights.shape != (length,):
            raise ValueError(f"row_weights must have shape ({length},)")
        if not np.isfinite(row_weights).all() or (row_weights < 0).any():
            raise ValueError("row_weights must be finite and non-negative")
    cell_weights = row_weights[:, None]
    mean_duration = float(config.get("mean_duration", 48))
    std_duration = float(config.get("std_duration", 24))
    min_duration = max(1, int(config.get("min_duration", 3)))
    max_duration = max(min_duration, int(config.get("max_duration", 168)))
    n_chem = min(max(0, int(config.get("n_chem", 0))), n_features)
    heldout = np.zeros_like(observed_mask, dtype=bool)

    def trim_to_remaining(candidate, weights, remaining):
        if float((candidate * weights).sum()) <= remaining:
            return candidate
        active_rows = np.flatnonzero(candidate.any(axis=1))
        if active_rows.size == 0:
            return candidate
        first, last = int(active_rows[0]), int(active_rows[-1])
        row_counts = (
            candidate[first:last + 1]
            * weights[first:last + 1]
        ).sum(axis=1)
        prefix_counts = np.cumsum(row_counts)
        suffix_counts = np.cumsum(row_counts[::-1])
        prefix_len = int(np.argmin(np.abs(prefix_counts - remaining))) + 1
        suffix_len = int(np.argmin(np.abs(suffix_counts - remaining))) + 1
        prefix_error = abs(float(prefix_counts[prefix_len - 1]) - remaining)
        suffix_error = abs(float(suffix_counts[suffix_len - 1]) - remaining)
        use_prefix = prefix_error < suffix_error or (
            prefix_error == suffix_error and bool(rng.integers(0, 2))
        )
        trimmed = np.zeros_like(candidate)
        if use_prefix:
            trimmed[first:first + prefix_len] = candidate[first:first + prefix_len]
        else:
            start = last - suffix_len + 1
            trimmed[start:last + 1] = candidate[start:last + 1]
        return trimmed

    def fill_family(columns, blocks_per_round):
        if len(columns) == 0:
            return
        eligible = observed_mask[:, columns]
        family_weights = cell_weights * eligible
        eligible_weight = float(family_weights.sum())
        if eligible_weight <= 0:
            return
        target_count = max(1.0, eligible_weight * target_ratio)
        attempts = 0
        max_attempts = max(1000, 20 * length)
        duration_pool = (
            _empirical_gap_durations(eligible)
            if config.get("duration_source") == "empirical" else None
        )

        count = 0.0
        while count < target_count and attempts < max_attempts:
            for _ in range(max(1, blocks_per_round)):
                attempts += 1
                block_start, duration = _sample_block_bounds(
                    length, rng, mean_duration, std_duration,
                    min_duration, max_duration, duration_pool=duration_pool,
                )
                block_end = block_start + duration
                candidate = (
                    eligible[block_start:block_end]
                    & ~heldout[block_start:block_end, columns]
                )
                if not candidate.any():
                    if attempts >= max_attempts:
                        break
                    continue
                block_weights = cell_weights[block_start:block_end]
                candidate = trim_to_remaining(
                    candidate, block_weights, target_count - count
                )
                heldout[block_start:block_end, columns] |= candidate
                count += float((candidate * block_weights).sum())
                if count >= target_count:
                    break

    fill_family(np.arange(n_chem), int(config.get("chem_blocks", 1)))
    fill_family(np.arange(n_chem, n_features), int(config.get("psd_blocks", 1)))

    if config.get("ensure_nonempty", False) and heldout.sum() == 0:
        observed_positions = np.argwhere(observed_mask)
        if len(observed_positions):
            row, col = observed_positions[int(rng.integers(len(observed_positions)))]
            heldout[row, col] = True
    return heldout


def _observed_runs(mask_1d):
    indices = np.flatnonzero(np.asarray(mask_1d, dtype=bool))
    if indices.size == 0:
        return
    cuts = np.where(np.diff(indices) > 1)[0] + 1
    for group in np.split(indices, cuts):
        yield int(group[0]), int(group[-1])


def _sample_anchor_constrained_series(observed_1d, target_count, rng,
                                      mean_duration=48.0, std_duration=24.0,
                                      min_duration=3, max_duration=168,
                                      duration_pool=None):
    available = np.asarray(observed_1d, dtype=bool).copy()
    heldout = np.zeros_like(available, dtype=bool)
    target_count = int(target_count)
    current = 0
    attempts = 0
    while current < target_count and attempts < 200_000:
        attempts += 1
        remaining = target_count - current
        if duration_pool is not None and len(duration_pool):
            duration = int(np.clip(rng.choice(duration_pool), min_duration, max_duration))
        else:
            duration = int(np.clip(
                rng.normal(mean_duration, std_duration), min_duration, max_duration
            ))
        if remaining < min_duration or current + duration > target_count:
            duration = remaining
        candidates = []
        weights = []
        for run_start, run_end in _observed_runs(available):
            n_starts = run_end - run_start + 1 - duration - 1
            if n_starts > 0:
                candidates.append((run_start, run_end))
                weights.append(n_starts)
        if not candidates:
            if duration <= min_duration:
                break
            continue
        weights = np.asarray(weights, dtype=np.float64)
        run_start, run_end = candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))]
        start = int(rng.integers(run_start + 1, run_end - duration + 1))
        end = start + duration
        heldout[start:end] = True
        available[start:end] = False
        current += duration
    return heldout


def sample_anchor_constrained_heldout_mask(
    observed_mask, ratio=0.10, seed=42, n_chem=None,
    mean_duration=48.0, std_duration=24.0, min_duration=3, max_duration=168,
    duration_source="parametric",
):
    """Generate 26e-style held-out gaps bounded by observed anchors.

    Chemistry is sampled per feature. PSD-like features share time gaps and
    require every PSD feature to be observed at the candidate timestamps.

    ``duration_source="empirical"`` bootstraps gap duration from each
    family's own real contiguous-missing run lengths instead of drawing from
    Normal(mean_duration, std_duration) -- see ``_empirical_gap_durations``
    for why a single mean/std can't represent real, heavy-tailed gap
    statistics. Falls back to the parametric draw when a family has no real
    gaps to bootstrap from.
    """
    observed_mask = np.asarray(observed_mask, dtype=bool)
    if observed_mask.ndim != 2:
        raise ValueError("observed_mask must be 2-D")
    n_rows, n_features = observed_mask.shape
    n_chem = n_features if n_chem is None else min(max(int(n_chem), 0), n_features)
    rng = np.random.default_rng(seed)
    heldout = np.zeros_like(observed_mask, dtype=bool)
    use_empirical = duration_source == "empirical"
    duration_kwargs = dict(
        mean_duration=mean_duration, std_duration=std_duration,
        min_duration=min_duration, max_duration=max_duration,
    )

    chem_pool = (
        _empirical_gap_durations(observed_mask[:, :n_chem])
        if use_empirical and n_chem > 0 else None
    )
    for feature in range(n_chem):
        observed_count = int(observed_mask[:, feature].sum())
        heldout[:, feature] = _sample_anchor_constrained_series(
            observed_mask[:, feature], int(observed_count * ratio), rng,
            duration_pool=chem_pool, **duration_kwargs,
        )

    if n_chem < n_features:
        psd_observed = observed_mask[:, n_chem:].all(axis=1)
        psd_pool = (
            _empirical_gap_durations(observed_mask[:, n_chem:])
            if use_empirical else None
        )
        heldout_time = _sample_anchor_constrained_series(
            psd_observed, int(psd_observed.sum() * ratio), rng,
            duration_pool=psd_pool, **duration_kwargs,
        )
        heldout[np.ix_(heldout_time, np.arange(n_chem, n_features))] = True
    return heldout


class WindowedTimeSeriesDataset(Dataset):
    """Windows a (already NaN-filled, already scaled) target/aux array pair.

    In 'train' mode, dynamic contiguous blocks of already-observed target
    points are hidden from the input while remaining in the loss target. In
    'val' mode, an externally generated selection mask is held fixed.
    """

    def __init__(
        self,
        target,
        aux,
        window_size,
        stride,
        mode="train",
        denoise_prob=0.0,
        seed=0,
        aux_mask=None,
        aux_mask_channel=True,
        dynamic_mask_config=None,
        selection_mask=None,
        fixed_mask=None,
        censor_mask=None,
    ):
        self.target = np.asarray(target, dtype=np.float32)
        self.aux = np.asarray(aux, dtype=np.float32)
        if self.target.ndim != 2 or self.aux.ndim != 2:
            raise ValueError("target and aux must both be 2-D arrays")
        if len(self.target) != len(self.aux):
            raise ValueError("target and aux must have the same number of rows")
        self.aux_mask = (~np.isnan(self.aux)) if aux_mask is None else np.asarray(aux_mask, dtype=bool)
        if self.aux_mask.shape != self.aux.shape:
            raise ValueError("aux_mask must have the same shape as aux")
        self.window_size = window_size
        self.mode = mode
        self.denoise_prob = denoise_prob if mode == "train" else 0.0
        self.aux_mask_channel = bool(aux_mask_channel)
        self.dynamic_mask_config = dict(dynamic_mask_config or {}) if mode == "train" else None
        self.dynamic_mask_scope = (
            self.dynamic_mask_config.get("scope", "window")
            if self.dynamic_mask_config else "window"
        )
        if self.dynamic_mask_scope not in {"window", "timeline_epoch"}:
            raise ValueError("dynamic mask scope must be 'window' or 'timeline_epoch'")
        self.selection_mask = None if selection_mask is None else np.asarray(selection_mask, dtype=bool)
        if self.selection_mask is not None and self.selection_mask.shape != self.target.shape:
            raise ValueError("selection_mask must have the same shape as target")
        self.fixed_mask = None if fixed_mask is None else np.asarray(fixed_mask, dtype=bool)
        if self.fixed_mask is not None and self.fixed_mask.shape != self.target.shape:
            raise ValueError("fixed_mask must have the same shape as target")
        # Below-detection-limit cells. They are excluded from obs_mask (they
        # are not point observations) but stay in the encoder input, where
        # they carry their substituted value.
        self.censor_mask = None if censor_mask is None else np.asarray(censor_mask, dtype=bool)
        if self.censor_mask is not None and self.censor_mask.shape != self.target.shape:
            raise ValueError("censor_mask must have the same shape as target")
        self.starts = compute_window_starts(len(self.target), window_size, stride)
        self.window_coverage = np.zeros(len(self.target), dtype=np.float64)
        for start in self.starts:
            self.window_coverage[start:start + self.window_size] += 1.0
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self._timeline_dynamic_mask = None
        if self.dynamic_mask_scope == "timeline_epoch":
            self.set_epoch(0)

    def __len__(self):
        return len(self.starts)

    def set_epoch(self, epoch):
        """Create one absolute-time dynamic mask shared by every window."""
        if not self.dynamic_mask_config or self.dynamic_mask_scope != "timeline_epoch":
            return
        eligible = ~np.isnan(self.target)
        if self.fixed_mask is not None:
            eligible &= ~self.fixed_mask
        epoch_seed = int(
            np.random.SeedSequence([self.seed, int(epoch)]).generate_state(1)[0]
        )
        self._timeline_dynamic_mask = sample_block_heldout_mask_to_ratio(
            eligible,
            self.dynamic_mask_config,
            seed=epoch_seed,
            row_weights=self.window_coverage,
        )

    def __getitem__(self, idx):
        start = self.starts[idx]
        end = start + self.window_size

        target_win = self.target[start:end]
        aux_win = self.aux[start:end]
        aux_mask_win = self.aux_mask[start:end]

        present = ~np.isnan(target_win)
        if self.censor_mask is None:
            censor_mask = np.zeros_like(present, dtype=np.float32)
            obs_mask = present.astype(np.float32)
        else:
            censored = present & self.censor_mask[start:end]
            censor_mask = censored.astype(np.float32)
            obs_mask = (present & ~censored).astype(np.float32)
        target_clean = np.nan_to_num(target_win, nan=0.0)
        cond = make_condition(aux_win, aux_mask_win, self.aux_mask_channel)

        # Everything the encoder is allowed to read: real observations plus
        # non-detects, which are informative even though they are not points.
        known_mask = obs_mask + censor_mask
        input_mask = known_mask.copy()
        heldout_mask = np.zeros_like(obs_mask)
        if self.fixed_mask is not None:
            heldout_mask = (self.fixed_mask[start:end] & obs_mask.astype(bool)).astype(np.float32)
            # A fixed selection mask is a permanent blind held-out set, not a
            # per-epoch denoising drop: exclude it from obs_mask (not just
            # input_mask) so the reconstruction loss -- computed over
            # obs_mask in the training loop -- never supervises on these
            # positions either. Otherwise the model gets direct gradient
            # signal to reconstruct exactly the points later reported as
            # held-out accuracy, inflating held-out metrics.
            obs_mask = obs_mask * (1.0 - heldout_mask)
            known_mask = obs_mask + censor_mask
            input_mask = known_mask.copy()
        if self.dynamic_mask_config:
            # Non-detects are droppable from the input too, so the model has
            # to predict "below the limit" from context rather than by
            # reading the substituted value back out.
            if self.dynamic_mask_scope == "timeline_epoch":
                dynamic_mask = self._timeline_dynamic_mask[start:end].astype(np.float32)
            else:
                dynamic_mask = sample_dynamic_heldout_mask(
                    known_mask.astype(bool), self.dynamic_mask_config, rng=self.rng
                ).astype(np.float32)
            # Held-out metrics need a ground-truth scalar, which a censored
            # cell does not have: score only the observed positions.
            heldout_mask = np.maximum(heldout_mask, dynamic_mask * obs_mask)
            input_mask = known_mask * (1.0 - dynamic_mask)
        elif self.selection_mask is not None:
            selection_mask = (self.selection_mask[start:end] & obs_mask.astype(bool)).astype(np.float32)
            heldout_mask = np.maximum(heldout_mask, selection_mask)
            input_mask = known_mask * (1.0 - selection_mask)
        if self.denoise_prob > 0:
            drop = (known_mask == 1.0) & (self.rng.random(known_mask.shape) < self.denoise_prob)
            input_mask[drop] = 0.0
        input_x = target_clean * input_mask

        return {
            "target": torch.from_numpy(target_clean),
            "cond": torch.from_numpy(cond),
            "obs_mask": torch.from_numpy(obs_mask),
            "censor_mask": torch.from_numpy(censor_mask),
            "heldout_mask": torch.from_numpy(heldout_mask),
            "input_x": torch.from_numpy(input_x),
            "input_mask": torch.from_numpy(input_mask),
        }
