"""Timeline masks with length-matched artificial gaps.

Everything that decides *where* values are hidden lives here, so the trainer
receives masks and knows nothing about gap lengths, feasibility or placement.

The mode is named for what it matches -- the family-level gap-length marginal of
the **training period's** natural missingness. It does not match season, joint
failures across species, Chem-PSD co-outage, the support around a gap, or the
loading regime.

Sampling note: to make the *cell-weighted* length distribution match the target,
gap durations are drawn from the natural **event** length distribution. A length
``l`` drawn with probability ``q(l)`` contributes cells in proportion to
``q(l) * l``; natural cell weight is proportional to ``count(l) * l``; so
``q(l) ∝ count(l)`` is exactly right, and dropping infeasible lengths then
renormalising redistributes the cell mass proportionally over what remains.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

GAP_CAP_HOURS_DEFAULT = 96
FAMILY_FLOORS = {'chem': 0.25, 'psd': 0.20}
LENGTH_BUCKETS = [1, 2, 6, 12, 24, 48, 96, 168, np.inf]
LENGTH_LABELS = ['1h', '2-5h', '6-11h', '12-23h', '24-47h', '48-95h', '96-167h', '>=168h']


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def run_bounds(series):
    """Inclusive run starts and ends of True, as two arrays."""
    flags = np.asarray(series, dtype=bool)
    if not flags.any():
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    edges = np.diff(np.concatenate(([0], flags.view(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1


def runs_of(series):
    """Inclusive (start, end) runs of True in a 1-D boolean array."""
    starts, ends = run_bounds(series)
    return list(zip(starts.tolist(), ends.tolist()))


def run_lengths(series):
    starts, ends = run_bounds(series)
    return ends - starts + 1


def family_slices(n_features, n_chem):
    return {'chem': slice(0, n_chem), 'psd': slice(n_chem, n_features)}


def family_series(mask, family):
    """The unit a gap is drawn on: one column per Chem species, one shared
    timestep series for PSD, which fails whole-spectrum."""
    if family == 'psd':
        return [mask.all(axis=1)] if mask.shape[1] else []
    return [mask[:, f] for f in range(mask.shape[1])]


# ---------------------------------------------------------------------------
# target distribution (fitted on the training period only)
# ---------------------------------------------------------------------------
@dataclass
class GapLengthTarget:
    """Empirical natural gap lengths of one family, as an event distribution."""

    family: str
    lengths: np.ndarray                 # one entry per natural gap event
    cap_hours: int = GAP_CAP_HOURS_DEFAULT

    def __post_init__(self):
        # Sorted once so a draw is a searchsorted plus an index, not a scan of
        # every natural event; the pool holds tens of thousands of them.
        self._sorted = np.sort(np.asarray(self.lengths, dtype=int))

    def cell_weighted_histogram(self, lengths=None):
        lengths = self.lengths if lengths is None else lengths
        if len(lengths) == 0:
            return np.zeros(len(LENGTH_LABELS))
        hist = np.histogram(lengths, bins=LENGTH_BUCKETS, weights=lengths)[0]
        return hist / hist.sum()

    def draw(self, rng, max_length):
        """One duration, capped and restricted to what the period can host."""
        limit = min(self.cap_hours, int(max_length))
        eligible = int(np.searchsorted(self._sorted, limit, side='right'))
        if eligible == 0:
            return None
        return int(self._sorted[rng.integers(eligible)])

    def coverage(self, max_length):
        """Share of natural missing *cells* at lengths this protocol can place."""
        if self.lengths.size == 0:
            return 0.0
        limit = min(self.cap_hours, int(max_length))
        keep = self.lengths[self.lengths <= limit]
        return float(keep.sum() / self.lengths.sum())

    def feasible_histogram(self, max_length=None):
        """The target after the cap and feasibility, renormalised.

        This -- not the raw natural histogram -- is what a realised mask can be
        compared against: mass at lengths the period cannot host is redistributed
        proportionally over the rest, by construction of the sampler.
        """
        limit = min(self.cap_hours, int(max_length)) if max_length else self.cap_hours
        keep = self.lengths[self.lengths <= limit]
        return self.cell_weighted_histogram(keep)


def fit_gap_length_targets(natural_observed, n_chem, cap_hours=GAP_CAP_HOURS_DEFAULT):
    """Fit one target per family from the natural missingness given.

    Call this with the TRAIN period only. Fitting it on the full series would let
    validation and test missingness shape the protocol.
    """
    missing = ~np.asarray(natural_observed, dtype=bool)
    targets = {}
    for family, sl in family_slices(missing.shape[1], n_chem).items():
        block = missing[:, sl]
        if block.shape[1] == 0:
            continue
        if family == 'psd':
            series = [block.any(axis=1)]          # whole-spectrum outage
        else:
            series = [block[:, f] for f in range(block.shape[1])]
        lengths = np.concatenate([run_lengths(s) for s in series]) if series else np.array([])
        if not np.any(lengths <= cap_hours):
            # A complete record or one with only longer outages has no empirical
            # sample within the cap. Use single-hour gaps so it can still train.
            lengths = np.array([1])
        targets[family] = GapLengthTarget(family, lengths.astype(int), cap_hours)
    return targets


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------
def sample_length_matched_series(available, target_cells, target, rng, max_attempts=100_000):
    """Hide ``target_cells`` cells of one series as anchor-bounded gaps.

    Anchor contract: one observed point immediately before and after each gap, so
    a gap of length L needs a contiguous available run of at least L + 2. This is
    the contract ``_sample_anchor_constrained_series`` already implements; it is
    stated here so that changing it is deliberate.
    """
    available = np.asarray(available, dtype=bool)
    hidden = np.zeros_like(available)
    durations = np.zeros(available.shape[0], dtype=float)
    placed, attempts = 0, 0
    lengths = []

    # The available runs are maintained incrementally: placing a gap splits one
    # run into the two pieces around it. Rescanning the whole series per
    # placement is what made this the dominant cost of an epoch.
    starts, ends = run_bounds(available)
    starts, ends = starts.tolist(), ends.tolist()

    while placed < target_cells and attempts < max_attempts and starts:
        attempts += 1
        run_len = np.asarray(ends, dtype=np.int64) - np.asarray(starts, dtype=np.int64) + 1
        duration = target.draw(rng, max_length=int(run_len.max()) - 2)
        if duration is None:
            break
        duration = min(duration, target_cells - placed)
        n_starts = run_len - duration - 1                    # one anchor each side
        eligible = np.flatnonzero(n_starts > 0)
        if eligible.size == 0:
            continue
        weights = n_starts[eligible].astype(float)
        choice = int(rng.choice(eligible.size, p=weights / weights.sum()))
        index = int(eligible[choice])
        run_start, run_end = starts[index], ends[index]
        start = int(rng.integers(run_start + 1, run_end - duration + 1))
        stop = start + duration

        hidden[start:stop] = True
        durations[start:stop] = duration
        placed += duration
        lengths.append(duration)

        left = (run_start, start - 1) if start - 1 >= run_start else None
        right = (stop, run_end) if stop <= run_end else None
        starts.pop(index)
        ends.pop(index)
        for piece in (right, left):                          # insert in order
            if piece is not None:
                starts.insert(index, piece[0])
                ends.insert(index, piece[1])

    return hidden, durations, np.array(lengths, dtype=int)


def generate_length_matched_mask(available, targets, n_chem, ratio, seed,
                                 denominator=None, cell_targets=None):
    """One mask over ``[T, D]``.

    ``available`` is what may still be hidden (observed, minus anything already
    spent). ``denominator`` fixes the per-family cell target against the set's
    ORIGINAL eligible count, so disjoint masks each take 10% of N0 rather than
    10% of what is left.
    """
    available = np.asarray(available, dtype=bool)
    rng = np.random.default_rng(seed)
    mask = np.zeros_like(available)
    gap_map = np.zeros(available.shape, dtype=float)
    stats = {}

    for family, sl in family_slices(available.shape[1], n_chem).items():
        block = available[:, sl]
        if block.shape[1] == 0 or family not in targets:
            continue
        if cell_targets is not None and family not in cell_targets:
            continue                      # a top-up round asks for one family only
        target = targets[family]
        n_cols = block.shape[1]
        realised, requested = [], 0

        if family == 'psd':
            base = denominator['psd'] if denominator else int(block.all(axis=1).sum()) * n_cols
            want_ts = (int(np.ceil(cell_targets[family] / n_cols)) if cell_targets
                       else int(np.floor(ratio * base / n_cols)))
            hidden, durations, lengths = sample_length_matched_series(
                block.all(axis=1), want_ts, target, rng)
            mask[np.ix_(hidden, range(sl.start, sl.stop))] = True
            for col in range(sl.start, sl.stop):
                gap_map[:, col] = durations
            requested, realised = want_ts, [lengths]
            achieved = int(hidden.sum())
        else:
            base = denominator['chem'] if denominator else int(block.sum())
            want = cell_targets[family] if cell_targets else int(np.floor(ratio * base))
            per_col = _split_target_over_columns(block, want)
            achieved = 0
            for f in range(n_cols):
                hidden, durations, lengths = sample_length_matched_series(
                    block[:, f], per_col[f], target, rng)
                mask[:, sl.start + f] = hidden
                gap_map[:, sl.start + f] = durations
                realised.append(lengths)
                achieved += int(hidden.sum())
            requested = want

        lengths = np.concatenate(realised) if realised else np.array([], dtype=int)
        stats[family] = {
            'requested_cells': int(requested * (n_cols if family == 'psd' else 1)),
            'achieved_cells': int(achieved * (n_cols if family == 'psd' else 1)),
            'events': int(lengths.size),
            'realised_ceiling': int(lengths.max()) if lengths.size else 0,
            'length_histogram': target.cell_weighted_histogram(lengths).tolist(),
            'target_histogram': target.cell_weighted_histogram().tolist(),
            'feasible_target_histogram': target.feasible_histogram().tolist(),
        }
        spent = stats[family]['achieved_cells']
        asked = stats[family]['requested_cells']
        stats[family]['shortfall_cells'] = int(max(asked - spent, 0))
    return mask, gap_map, stats


def _split_target_over_columns(block, want):
    """Spread a family cell target over columns in proportion to what each holds."""
    counts = block.sum(axis=0).astype(float)
    if counts.sum() == 0:
        return np.zeros(block.shape[1], dtype=int)
    share = counts / counts.sum() * want
    out = np.floor(share).astype(int)
    remainder = want - out.sum()
    if remainder > 0:
        order = np.argsort(-(share - out))
        out[order[:remainder]] += 1
    return out


def window_starts(n_hours, window, stride):
    return list(range(0, max(n_hours - window + 1, 0), stride))


def restore_for_window_support(observed, hidden, n_chem, window, stride,
                               floors=None, max_rounds=10):
    """Restore whole gaps until every window meets its family floor.

    Done on the timeline mask, not per window: a cell must have the same ORT/MIT
    identity in every window that contains it, which a window-local guard cannot
    promise. Whole gaps are restored rather than trimmed, so the realised length
    distribution is not reshaped.

    Windows already below the floor from natural missingness alone are exempt:
    masking did not cause them and restoring cannot fix them.
    """
    floors = floors or FAMILY_FLOORS
    observed = np.asarray(observed, dtype=bool)
    hidden = np.asarray(hidden, dtype=bool).copy()
    restored_cells = 0

    for _ in range(max_rounds):
        changed = False
        for start in window_starts(observed.shape[0], window, stride):
            stop = start + window
            for family, sl in family_slices(observed.shape[1], n_chem).items():
                if observed[start:stop, sl].shape[1] == 0:
                    continue
                floor = floors[family]
                natural_rate = observed[start:stop, sl].mean()
                if natural_rate < floor:
                    continue                       # exempt: not caused by masking
                visible = observed[start:stop, sl] & ~hidden[start:stop, sl]
                if visible.mean() >= floor:
                    continue
                restored_cells += _restore_gaps_in_window(
                    observed, hidden, start, stop, sl, family, floor)
                changed = True
        if not changed:
            return hidden, restored_cells
    raise RuntimeError('window support restoration did not converge')


def _restore_gaps_in_window(observed, hidden, start, stop, sl, family, floor):
    """Restore whole gaps overlapping one window, **shortest first**, until it
    meets the floor. Returns the number of cells restored.

    Shortest first costs more restorations to clear the same deficit, but it
    protects the long gaps: they are the scarce part of the length distribution
    and the part the evaluation masks keep. Earliest-first removed them
    preferentially, because a long gap is more likely to overlap a sparse window.
    """
    restored = 0
    if family == 'psd':
        units = [(0, hidden[:, sl].any(axis=1))]
    else:
        units = [(f, hidden[:, sl][:, f]) for f in range(hidden[:, sl].shape[1])]
    gaps = []
    for unit, series in units:
        for g_start, g_end in runs_of(series):
            if g_end >= start and g_start < stop:
                gaps.append((g_end - g_start + 1, g_start, g_end, unit))
    gaps.sort()
    gaps = [(g_start, g_end, unit) for _, g_start, g_end, unit in gaps]
    for g_start, g_end, unit in gaps:
        visible = observed[start:stop, sl] & ~hidden[start:stop, sl]
        if visible.mean() >= floor:
            break
        if family == 'psd':
            restored += int(hidden[g_start:g_end + 1, sl].sum())
            hidden[g_start:g_end + 1, sl] = False
        else:
            col = sl.start + unit
            restored += int(hidden[g_start:g_end + 1, col].sum())
            hidden[g_start:g_end + 1, col] = False
    return restored


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------
@dataclass
class TrainingMasks:
    """Full-record protocol with a fixed evaluation mask and epoch-wise masks."""

    n_chem: int
    train_observed: np.ndarray
    train_eho: np.ndarray
    window: int
    stride: int
    ratio: float = 0.10
    cap_hours: int = GAP_CAP_HOURS_DEFAULT
    tho_base_seed: int = 1000
    targets: dict = field(init=False)

    def __post_init__(self):
        self.targets = fit_gap_length_targets(self.train_observed, self.n_chem, self.cap_hours)

    @property
    def tho_pool(self):
        """Observed train cells that training may hide: not the train eHO."""
        return self.train_observed & ~self.train_eho

    def training_mask(self, epoch, top_up_rounds=3):
        """The timeline tHO for one epoch: same identity in every window.

        Support restoration removes whole gaps, which leaves the family below its
        requested rate -- badly so for PSD, where one restored gap costs 230
        cells. Each round redraws the shortfall from what is still available and
        restores again, so the realised rate tracks the requested one instead of
        drifting below it.
        """
        pool = self.tho_pool
        seed = self.tho_base_seed + int(epoch)
        mask, _, stats = generate_length_matched_mask(
            pool, self.targets, self.n_chem, self.ratio, seed)
        mask, restored = restore_for_window_support(
            pool, mask, self.n_chem, self.window, self.stride)
        rounds = []

        for extra in range(top_up_rounds):
            deficit = {}
            for family, sl in family_slices(pool.shape[1], self.n_chem).items():
                if family not in stats:
                    continue
                achieved = int(mask[:, sl].sum())
                short = stats[family]['requested_cells'] - achieved
                if short > 0:
                    deficit[family] = short
            rounds.append({'restored_cells': int(restored), 'deficit': dict(deficit)})
            if not deficit:
                break
            top_up, _, _ = generate_length_matched_mask(
                pool & ~mask, self.targets, self.n_chem, self.ratio,
                seed + 10_000 * (extra + 1), cell_targets=deficit)
            combined, restored = restore_for_window_support(
                pool, mask | top_up, self.n_chem, self.window, self.stride)
            if int(combined.sum()) <= int(mask.sum()):
                break                                  # no progress; stop
            mask = combined

        for family, sl in family_slices(pool.shape[1], self.n_chem).items():
            if family in stats:
                achieved = int(mask[:, sl].sum())
                stats[family]['achieved_cells'] = achieved
                stats[family]['shortfall_cells'] = int(
                    max(stats[family]['requested_cells'] - achieved, 0))
                eligible = int(pool[:, sl].sum())
                stats[family]['realised_ratio'] = achieved / max(eligible, 1)
        stats['top_up_rounds'] = rounds
        stats['restored_cells'] = int(restored)
        stats['hash'] = hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()[:16]
        return mask, stats
