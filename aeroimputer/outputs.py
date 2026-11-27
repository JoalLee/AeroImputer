"""Output formatting and diagnostics for AeroImputer."""

from pathlib import Path

import numpy as np
import pandas as pd


def trapezoid_position_weights(window_size, edge_frac=0.2):
    """Position envelope used to downweight window edges during overlap-add.

    1 in the middle, linear ramp over ``edge_frac`` of the window at each
    edge, matching the research trapezoidal_window_weights envelope: an
    edge timestep has less surrounding context within that window's
    representation, so it should contribute less to the overlap-add mix.
    """
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if window_size == 1:
        return np.ones(1, dtype=np.float64)
    edge_len = max(1, int(round(window_size * edge_frac)))
    if 2 * edge_len >= window_size:
        edge_len = max(1, (window_size - 1) // 2)
    weights = np.ones(window_size, dtype=np.float64)
    ramp = (np.arange(edge_len) + 1.0) / (edge_len + 1.0)
    weights[:edge_len] = ramp
    weights[-edge_len:] = ramp[::-1]
    return weights


def _compute_support_diagnostics(obs_mask, context_window=72):
    """Describe each missing run without claiming model calibration.

    Risk tiers are operational heuristics based on gap length and bilateral
    observed context. They are not learned probabilities and should not replace
    held-out evaluation on the user's dataset.
    """
    observed = np.asarray(obs_mask, dtype=bool)
    n_rows, n_features = observed.shape
    gap_length = np.zeros((n_rows, n_features), dtype=np.int32)
    left_context = np.full((n_rows, n_features), np.nan, dtype=np.float64)
    right_context = np.full((n_rows, n_features), np.nan, dtype=np.float64)
    risk = np.full((n_rows, n_features), "observed", dtype=object)

    for feature in range(n_features):
        missing = ~observed[:, feature]
        starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
        ends = np.flatnonzero(missing & ~np.r_[missing[1:], False]) + 1
        for start, end in zip(starts, ends):
            length = int(end - start)
            left = observed[max(0, start - context_window):start, feature]
            right = observed[end:min(n_rows, end + context_window), feature]
            left_fraction = float(left.mean()) if left.size else 0.0
            right_fraction = float(right.mean()) if right.size else 0.0
            gap_length[start:end, feature] = length
            left_context[start:end, feature] = left_fraction
            right_context[start:end, feature] = right_fraction
            if length <= 12 and left_fraction >= 0.75 and right_fraction >= 0.75:
                tier = "low"
            elif length >= 96 or min(left_fraction, right_fraction) < 0.25:
                tier = "high"
            else:
                tier = "moderate"
            risk[start:end, feature] = tier

    return {
        "gap_length": gap_length,
        "left_context_fraction": left_context,
        "right_context_fraction": right_context,
        "heuristic_risk_tier": risk,
    }


def write_imputed_wide_outputs(result_df, output_dir, data_schema):
    """Write imputed means and interval bounds in the original wide shape.

    ``impute`` intentionally returns a tidy long-format table so uncertainty
    and observation-state diagnostics remain attached to every cell.  This
    helper projects the mean and the configured lower/upper predictive bounds
    back to the two target modality contracts: one row per timestamp and one
    column per feature.  Observed values are already restored by ``impute``;
    censored and missing cells therefore use the model's constrained/imputed
    summaries.
    """
    required = {"timestamp", "feature", "imputed_mean", "q_lower", "q_upper"}
    missing = sorted(required - set(result_df.columns))
    if missing:
        raise ValueError(
            f"Imputed result is missing columns required for wide output: {missing}"
        )

    key_columns = result_df[["timestamp", "feature"]]
    if key_columns.duplicated().any():
        raise ValueError("Imputed result contains duplicate (timestamp, feature) rows")

    expected_features = list(data_schema.target_cols)
    present_features = set(result_df["feature"])
    missing_features = [feature for feature in expected_features if feature not in present_features]
    if missing_features:
        raise ValueError(
            f"Imputed result is missing schema features: {missing_features[:5]}"
        )
    unexpected_features = sorted(present_features - set(expected_features))
    if unexpected_features:
        raise ValueError(
            f"Imputed result contains features outside the schema: {unexpected_features[:5]}"
        )

    timestamps = pd.Index(pd.unique(result_df["timestamp"]), name=data_schema.timestamp_col)
    wide_frames = {}
    for summary_name in ("imputed_mean", "q_lower", "q_upper"):
        summary = result_df.pivot(
            index="timestamp", columns="feature", values=summary_name
        )
        summary = summary.reindex(index=timestamps, columns=expected_features)
        if summary.isna().any().any():
            missing_cells = int(summary.isna().sum().sum())
            raise ValueError(
                f"Imputed wide {summary_name} output is incomplete: "
                f"{missing_cells} timestamp-feature cells are missing"
            )
        wide_frames[summary_name] = summary

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for modality, columns in (
        ("chem", list(data_schema.chemistry_cols)),
        ("psd", list(data_schema.psd_cols)),
    ):
        if not columns:
            continue
        mean_frame = wide_frames["imputed_mean"].loc[:, columns].reset_index()
        mean_path = output_dir / f"imputed_{modality}.csv"
        mean_frame.to_csv(mean_path, index=False)
        outputs[modality] = mean_path
        for summary_name, suffix in (("q_lower", "lower"), ("q_upper", "upper")):
            bound_frame = wide_frames[summary_name].loc[:, columns].reset_index()
            bound_path = output_dir / f"imputed_{modality}_{suffix}.csv"
            bound_frame.to_csv(bound_path, index=False)
            outputs[f"{modality}_{suffix}"] = bound_path
    return outputs
