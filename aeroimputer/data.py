"""Read, align and validate hourly aerosol CSVs or DataFrames."""
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import TIME_CYCLICAL_COLS, DataSchema, ModalityFiles, ModalityInputs


SUPPORTED_TARGET_TRANSFORMS = {"none", "log1p"}
WIND_RAW_COLUMNS = ("WS", "WD")
WIND_COMPONENT_COLUMNS = ("wind_u", "wind_v")
WIND_ENCODING = "ws_wd_to_uv_v1"


def compute_time_cyclical_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour/day-of-week/month sin-cos features derived from a timestamp index.

    Column order matches ``TIME_CYCLICAL_COLS``. These are computed from the
    timestamp only, so they are always fully observed and reproduce
    identically at training and inference time -- unlike meteorology, there
    is no gap to fill or mismatch to guard against.
    """
    hour_frac = index.hour + index.minute / 60.0
    dow = index.dayofweek
    month = index.month - 1
    hour_angle = 2 * np.pi * hour_frac / 24.0
    dow_angle = 2 * np.pi * dow / 7.0
    month_angle = 2 * np.pi * month / 12.0
    return pd.DataFrame(
        {
            "time_hour_sin": np.sin(hour_angle),
            "time_hour_cos": np.cos(hour_angle),
            "time_dow_sin": np.sin(dow_angle),
            "time_dow_cos": np.cos(dow_angle),
            "time_month_sin": np.sin(month_angle),
            "time_month_cos": np.cos(month_angle),
        },
        index=index,
    )[TIME_CYCLICAL_COLS]


def transform_target_values(array, transform="none"):
    """Transform target values before fitting/scaling the model input."""
    if transform not in SUPPORTED_TARGET_TRANSFORMS:
        raise ValueError(
            f"Unsupported target transform {transform!r}; "
            f"choose from {sorted(SUPPORTED_TARGET_TRANSFORMS)}"
        )
    values = np.asarray(array, dtype=np.float64)
    if transform == "none":
        return values.copy()
    finite = np.isfinite(values)
    if np.any(values[finite] < 0):
        raise ValueError("target_transform='log1p' requires non-negative finite target values")
    out = values.copy()
    out[finite] = np.log1p(out[finite])
    return out


def inverse_target_values(array, transform="none"):
    """Map model-space target values back to the physical output scale."""
    if transform not in SUPPORTED_TARGET_TRANSFORMS:
        raise ValueError(
            f"Unsupported target transform {transform!r}; "
            f"choose from {sorted(SUPPORTED_TARGET_TRANSFORMS)}"
        )
    values = np.asarray(array, dtype=np.float64)
    if transform == "none":
        return values.copy()
    return np.expm1(values).clip(min=0.0)


def _resolve_time_grid(index, expected_frequency=None):
    """Return a concrete pandas offset for an observed timestamp index."""
    if expected_frequency:
        try:
            return pd.tseries.frequencies.to_offset(expected_frequency)
        except ValueError as exc:
            raise ValueError(
                f"Invalid expected_frequency={expected_frequency!r}"
            ) from exc
    if len(index) < 2:
        return None
    diffs = index.to_series().diff().dropna()
    if diffs.empty:
        return None
    mode = diffs.mode()
    if mode.empty or mode.iloc[0] <= pd.Timedelta(0):
        return None
    return pd.tseries.frequencies.to_offset(mode.iloc[0])


def _source_label(source, index=None):
    if isinstance(source, pd.DataFrame):
        suffix = f":{index}" if index is not None else ""
        return f"<dataframe{suffix}>"
    return str(source)


def _read_tabular_source(source, *, header_only=False):
    if isinstance(source, pd.DataFrame):
        return source.iloc[:0].copy() if header_only else source.copy()
    return pd.read_csv(source, nrows=0 if header_only else None)


def _matching_column(columns, wanted):
    """Find one column by case-insensitive name, rejecting ambiguous headers."""
    matches = [
        column
        for column in columns
        if isinstance(column, str) and column.casefold() == wanted.casefold()
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple columns match {wanted!r}: {matches}")
    return matches[0] if matches else None


def canonicalize_wind_column_names(columns):
    """Replace a raw ``WS``/``WD`` pair with the canonical ``wind_u``/``wind_v`` pair."""
    columns = list(columns)
    raw_speed = _matching_column(columns, WIND_RAW_COLUMNS[0])
    raw_direction = _matching_column(columns, WIND_RAW_COLUMNS[1])
    if raw_speed is None and raw_direction is None:
        return columns
    if raw_speed is None or raw_direction is None:
        # Leave a one-sided pair untouched so generic datasets can still use a
        # standalone WS or WD column. A schema that requires wind_u/wind_v will
        # fail later with the normal missing-column error.
        return columns

    vector_u = _matching_column(columns, WIND_COMPONENT_COLUMNS[0])
    vector_v = _matching_column(columns, WIND_COMPONENT_COLUMNS[1])
    if vector_u is not None or vector_v is not None:
        raise ValueError(
            "Meteorology contains both raw WS/WD and derived wind_u/wind_v; "
            "provide only one wind representation"
        )

    output = []
    inserted = False
    raw_columns = {raw_speed, raw_direction}
    for column in columns:
        if column in raw_columns:
            if not inserted:
                output.extend(WIND_COMPONENT_COLUMNS)
                inserted = True
        else:
            output.append(column)
    return output


def canonicalize_wind_columns(frame, auxiliary_columns=None):
    """Convert raw meteorological WS/WD values into circular-safe vector components.

    The conversion follows the research pipeline's meteorological convention:
    ``theta = (270 - WD)`` in mathematical-angle degrees, followed by
    ``wind_u = WS*cos(theta)`` and ``wind_v = WS*sin(theta)``.  Only columns
    named in ``auxiliary_columns`` are eligible for conversion, so a target
    column with a coincidental name is never rewritten.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    auxiliary_columns = list(frame.columns if auxiliary_columns is None else auxiliary_columns)
    output_auxiliary_columns = canonicalize_wind_column_names(auxiliary_columns)
    if output_auxiliary_columns == auxiliary_columns:
        return frame

    raw_speed = _matching_column(auxiliary_columns, WIND_RAW_COLUMNS[0])
    raw_direction = _matching_column(auxiliary_columns, WIND_RAW_COLUMNS[1])
    if raw_speed not in frame.columns or raw_direction not in frame.columns:
        raise ValueError(
            "WS/WD were requested as auxiliary columns but could not be found "
            "in the loaded frame"
        )

    original_columns = list(frame.columns)
    output = frame.copy()
    speed = pd.to_numeric(output[raw_speed], errors="coerce").to_numpy(dtype=float)
    direction = pd.to_numeric(output[raw_direction], errors="coerce").to_numpy(dtype=float)
    direction_rad = np.deg2rad((270.0 - direction) % 360.0)
    output[WIND_COMPONENT_COLUMNS[0]] = speed * np.cos(direction_rad)
    output[WIND_COMPONENT_COLUMNS[1]] = speed * np.sin(direction_rad)

    keep_columns = []
    inserted = False
    raw_columns = {raw_speed, raw_direction}
    for column in original_columns:
        if column in raw_columns:
            if not inserted:
                keep_columns.extend(WIND_COMPONENT_COLUMNS)
                inserted = True
        else:
            keep_columns.append(column)
    output = output.loc[:, keep_columns]
    output.attrs = frame.attrs.copy()
    output.attrs["wind_encoding"] = WIND_ENCODING
    return output


def _available_source_columns(csv_paths):
    columns = []
    for source in csv_paths:
        table = _read_tabular_source(source, header_only=True)
        for column in table.columns:
            if column not in columns:
                columns.append(column)
    return columns


def _resolve_wind_source_columns(csv_paths, target_cols, aux_cols):
    """Resolve canonical wind requests to raw source aliases when necessary."""
    aux_cols = list(aux_cols)
    requested_u = _matching_column(aux_cols, WIND_COMPONENT_COLUMNS[0])
    requested_v = _matching_column(aux_cols, WIND_COMPONENT_COLUMNS[1])
    if requested_u is None or requested_v is None:
        return aux_cols

    # Do not reinterpret a raw pair that is explicitly part of the target.
    if (
        _matching_column(target_cols, WIND_RAW_COLUMNS[0]) is not None
        or _matching_column(target_cols, WIND_RAW_COLUMNS[1]) is not None
    ):
        return aux_cols

    available = _available_source_columns(csv_paths)
    source_u = _matching_column(available, WIND_COMPONENT_COLUMNS[0])
    source_v = _matching_column(available, WIND_COMPONENT_COLUMNS[1])
    source_speed = _matching_column(available, WIND_RAW_COLUMNS[0])
    source_direction = _matching_column(available, WIND_RAW_COLUMNS[1])
    if source_u is not None or source_v is not None:
        if source_speed is not None or source_direction is not None:
            raise ValueError(
                "Input sources contain both raw WS/WD and derived wind_u/wind_v"
            )
        return aux_cols
    if source_speed is None or source_direction is None:
        return aux_cols

    return [
        (
            source_speed
            if column == requested_u
            else source_direction
            if column == requested_v
            else column
        )
        for column in aux_cols
    ]


def _prepare_timestamp_index(df, timestamp_col, source_label):
    if timestamp_col in df.columns:
        raw_timestamps = df[timestamp_col]
        try:
            timestamps = pd.to_datetime(raw_timestamps, errors="raise")
        except Exception as exc:
            raise ValueError(f"Invalid timestamps in {source_label}: {exc}") from exc
        if timestamps.isna().any():
            raise ValueError(f"Missing timestamps found in {source_label}")
        return df.assign(**{timestamp_col: timestamps}).set_index(timestamp_col)
    if isinstance(df.index, pd.DatetimeIndex):
        indexed = df.copy()
        indexed.index = pd.to_datetime(indexed.index, errors="raise")
        indexed.index.name = timestamp_col
        if indexed.index.isna().any():
            raise ValueError(f"Missing timestamps found in {source_label}")
        return indexed
    raise ValueError(f"'{timestamp_col}' not found in columns of {source_label}")


def load_frame(
    csv_paths,
    timestamp_col,
    target_cols,
    aux_cols,
    *,
    expected_frequency=None,
    time_grid_policy="strict",
    duplicate_timestamp_policy="error",
    canonicalize_wind=False,
):
    """Load named time-series columns and enforce an explicit time-grid contract.

    ``time_grid_policy`` is ``strict`` (reject missing/irregular timestamps),
    ``reindex`` (insert missing grid rows as NaN), or ``row_order`` (legacy
    behavior; timestamps are sorted but row spacing is not validated).
    """
    if isinstance(csv_paths, (str, Path, pd.DataFrame)):
        csv_paths = [csv_paths]
    csv_paths = list(csv_paths)
    if not csv_paths:
        raise ValueError("At least one CSV path is required")
    target_cols = list(target_cols)
    aux_cols = list(aux_cols)
    overlap = sorted(set(target_cols) & set(aux_cols))
    if overlap:
        raise ValueError(f"Columns cannot be both target and auxiliary: {overlap}")
    if not target_cols:
        raise ValueError("At least one target column is required")
    if time_grid_policy not in {"strict", "reindex", "row_order"}:
        raise ValueError(
            "time_grid_policy must be 'strict', 'reindex', or 'row_order'"
        )
    if duplicate_timestamp_policy not in {"error", "first"}:
        raise ValueError(
            "duplicate_timestamp_policy must be 'error' or 'first'"
        )

    source_aux_cols = (
        _resolve_wind_source_columns(csv_paths, target_cols, aux_cols)
        if canonicalize_wind
        else aux_cols
    )
    required = target_cols + source_aux_cols
    selected_frames = []
    sources = {}
    for source_index, source in enumerate(csv_paths):
        label = _source_label(source, source_index)
        df = _prepare_timestamp_index(
            _read_tabular_source(source), timestamp_col, label
        )
        duplicate_count = int(df.index.duplicated(keep=False).sum())
        if duplicate_count:
            if duplicate_timestamp_policy == "error":
                raise ValueError(
                    f"{label} contains {duplicate_count} rows with duplicate timestamps"
                )
            df = df[~df.index.duplicated(keep="first")]

        present = [column for column in required if column in df.columns]
        for column in present:
            if column in sources:
                raise ValueError(
                    f"Column {column!r} appears in multiple CSVs/sources: "
                    f"{sources[column]} and {label}"
                )
            sources[column] = label
        if present:
            selected_frames.append(df[present])

    missing = [column for column in required if column not in sources]
    if missing:
        raise ValueError(f"Columns not found in the loaded data: {missing}")
    if not selected_frames:
        raise ValueError("No requested columns were loaded")

    merged = pd.concat(selected_frames, axis=1, join="outer").sort_index()
    if not merged.index.is_monotonic_increasing:
        raise ValueError("Timestamp index could not be sorted monotonically")
    if merged.index.has_duplicates:
        raise ValueError("Duplicate timestamps remain after CSV merge")

    for column in required:
        try:
            merged[column] = pd.to_numeric(merged[column], errors="raise")
        except Exception as exc:
            raise ValueError(f"Column {column!r} must be numeric") from exc
    all_missing_targets = [
        column for column in target_cols if merged[column].isna().all()
    ]
    if all_missing_targets:
        raise ValueError(
            f"Target columns contain no observed values: {all_missing_targets}"
        )

    frequency = None
    if time_grid_policy != "row_order" and len(merged.index) > 1:
        frequency = _resolve_time_grid(merged.index, expected_frequency)
        if frequency is None:
            raise ValueError(
                "Could not determine a positive time frequency; pass "
                "expected_frequency explicitly or use time_grid_policy='row_order'"
            )
        full_index = pd.date_range(
            start=merged.index.min(),
            end=merged.index.max(),
            freq=frequency,
            tz=merged.index.tz,
        )
        if not merged.index.equals(full_index):
            missing_rows = int(len(full_index.difference(merged.index)))
            off_grid_rows = int(len(merged.index.difference(full_index)))
            if time_grid_policy == "strict":
                raise ValueError(
                    "Timestamp grid is irregular: "
                    f"frequency={frequency.freqstr}, missing_grid_rows={missing_rows}, "
                    f"off_grid_rows={off_grid_rows}. Use time_grid_policy='reindex' "
                    "to insert missing rows as NaN."
                )
            if off_grid_rows:
                raise ValueError(
                    f"Cannot reindex: {off_grid_rows} timestamps are off the "
                    f"{frequency.freqstr} grid"
                )
            merged = merged.reindex(full_index)
            merged.index.name = timestamp_col

    resolved_aux_cols = (
        canonicalize_wind_column_names(source_aux_cols)
        if canonicalize_wind
        else aux_cols
    )
    if canonicalize_wind:
        merged = canonicalize_wind_columns(merged, source_aux_cols)
    merged = merged[[*target_cols, *resolved_aux_cols]]

    merged.attrs["frequency"] = frequency.freqstr if frequency is not None else None
    merged.attrs["timezone"] = str(merged.index.tz) if merged.index.tz is not None else None
    merged.attrs["time_grid_policy"] = time_grid_policy
    if canonicalize_wind and set(WIND_COMPONENT_COLUMNS).issubset(resolved_aux_cols):
        merged.attrs["wind_encoding"] = WIND_ENCODING
    return merged


def _discover_modality_columns(sources_input, timestamp_col, modality):
    """Return non-timestamp columns in deterministic source/column order."""
    columns = []
    sources = {}
    for source_index, source in enumerate(sources_input):
        label = _source_label(source, source_index)
        table = _read_tabular_source(source, header_only=True)
        has_timestamp_column = timestamp_col in table.columns
        has_datetime_index = isinstance(table.index, pd.DatetimeIndex)
        if not has_timestamp_column and not has_datetime_index:
            raise ValueError(f"'{timestamp_col}' not found in columns of {label}")
        discovered = [
            column for column in table.columns if column != timestamp_col
        ]
        if not discovered:
            raise ValueError(f"{modality} source {label} contains no value columns")
        for column in discovered:
            if column in sources:
                raise ValueError(
                    f"Column {column!r} appears in multiple {modality} sources: "
                    f"{sources[column]} and {label}"
                )
            sources[column] = label
            columns.append(column)
    return columns


def _resolve_psd_columns(columns):
    parsed = []
    for column in columns:
        try:
            diameter = float(column)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"PSD column {column!r} is not a numeric particle diameter in nm"
            ) from exc
        if not np.isfinite(diameter) or diameter <= 0:
            raise ValueError(f"PSD diameter must be positive and finite, got {column!r}")
        parsed.append((diameter, column))
    parsed.sort(key=lambda item: item[0])
    diameters = [item[0] for item in parsed]
    if any(b <= a for a, b in zip(diameters, diameters[1:])):
        raise ValueError("PSD CSV contains duplicate particle diameters")
    return [item[1] for item in parsed], diameters


def load_modality_frame(
    files,
    timestamp_col="time",
    *,
    expected_schema=None,
    expected_frequency=None,
    time_grid_policy="strict",
    duplicate_timestamp_policy="error",
    add_time_cyclical_features=False,
):
    """Load Chem, PSD, and meteorology CSVs without manual column lists.

    Chemistry and meteorology preserve file/column order. PSD columns must be
    numeric diameters in nm and are sorted into strictly increasing diameter
    order. When ``expected_schema`` is supplied (inference), exact column sets
    are enforced and the training-time order is reused.
    """
    if isinstance(files, dict):
        files = ModalityInputs.from_dict(files)
    elif isinstance(files, ModalityFiles):
        files = ModalityInputs.from_files(files)
    if not isinstance(files, ModalityInputs):
        raise TypeError(
            "files must be ModalityFiles, ModalityInputs, or a compatible dict"
        )
    if isinstance(expected_schema, dict):
        expected_schema = DataSchema.from_dict(expected_schema)

    chemistry_cols = _discover_modality_columns(
        files.chemistry, timestamp_col, "chemistry"
    ) if files.chemistry else []
    psd_discovered = _discover_modality_columns(
        files.psd, timestamp_col, "PSD"
    ) if files.psd else []
    psd_cols, psd_diameters = _resolve_psd_columns(psd_discovered) if psd_discovered else ([], [])
    meteorology_input_cols = _discover_modality_columns(
        files.meteorology, timestamp_col, "meteorology"
    ) if files.meteorology else []
    canonicalize_wind = True

    if expected_schema is not None:
        if timestamp_col != expected_schema.timestamp_col:
            raise ValueError(
                f"timestamp_col={timestamp_col!r} does not match bundle schema "
                f"{expected_schema.timestamp_col!r}"
            )
        # Keep older bundles whose schema explicitly contains raw WS/WD
        # readable. New schemas use wind_u/wind_v and accept either raw or
        # already-derived input at inference time.
        expected_uses_raw_wind = (
            _matching_column(expected_schema.meteorology_cols, WIND_RAW_COLUMNS[0])
            is not None
            and _matching_column(expected_schema.meteorology_cols, WIND_RAW_COLUMNS[1])
            is not None
            and _matching_column(expected_schema.meteorology_cols, WIND_COMPONENT_COLUMNS[0])
            is None
            and _matching_column(expected_schema.meteorology_cols, WIND_COMPONENT_COLUMNS[1])
            is None
        )
        canonicalize_wind = not expected_uses_raw_wind
        meteorology_cols = (
            canonicalize_wind_column_names(meteorology_input_cols)
            if canonicalize_wind
            else list(meteorology_input_cols)
        )
        discovered_by_modality = {
            "chemistry": chemistry_cols,
            "psd": psd_cols,
            "meteorology": meteorology_cols,
        }
        expected_by_modality = {
            "chemistry": expected_schema.chemistry_cols,
            "psd": expected_schema.psd_cols,
            "meteorology": expected_schema.meteorology_cols,
        }
        for modality, expected in expected_by_modality.items():
            discovered = discovered_by_modality[modality]
            missing = sorted(set(expected) - set(discovered))
            extra = sorted(set(discovered) - set(expected))
            if missing or extra:
                raise ValueError(
                    f"{modality} columns do not match training schema: "
                    f"missing={missing}, extra={extra}"
                )
        chemistry_cols = list(expected_schema.chemistry_cols)
        psd_cols = list(expected_schema.psd_cols)
        psd_diameters = list(expected_schema.psd_diameters_nm)
        meteorology_cols = list(expected_schema.meteorology_cols)
        expected_frequency = expected_schema.frequency or expected_frequency
        time_grid_policy = expected_schema.time_grid_policy
        duplicate_timestamp_policy = expected_schema.duplicate_timestamp_policy
        add_time_cyclical_features = expected_schema.add_time_cyclical_features
    else:
        meteorology_cols = canonicalize_wind_column_names(meteorology_input_cols)

    all_modality_columns = [*chemistry_cols, *psd_cols, *meteorology_cols]
    cross_modality_duplicates = sorted(
        {column for column in all_modality_columns if all_modality_columns.count(column) > 1}
    )
    if cross_modality_duplicates:
        raise ValueError(
            "Columns cannot appear in multiple modalities: "
            f"{cross_modality_duplicates}"
        )

    target_cols = [*chemistry_cols, *psd_cols]
    frame = load_frame(
        files.all_sources,
        timestamp_col,
        target_cols,
        meteorology_input_cols,
        expected_frequency=expected_frequency,
        time_grid_policy=time_grid_policy,
        duplicate_timestamp_policy=duplicate_timestamp_policy,
        canonicalize_wind=canonicalize_wind,
    )
    actual_timezone = frame.attrs.get("timezone")
    if expected_schema is not None and actual_timezone != expected_schema.timezone:
        raise ValueError(
            "timezone does not match training schema: "
            f"expected={expected_schema.timezone!r}, actual={actual_timezone!r}"
        )
    if add_time_cyclical_features:
        frame = pd.concat([frame, compute_time_cyclical_features(frame.index)], axis=1)
    schema = DataSchema(
        timestamp_col=timestamp_col,
        chemistry_cols=chemistry_cols,
        psd_cols=psd_cols,
        meteorology_cols=meteorology_cols,
        frequency=frame.attrs.get("frequency"),
        timezone=actual_timezone,
        time_grid_policy=time_grid_policy,
        duplicate_timestamp_policy=duplicate_timestamp_policy,
        psd_diameters_nm=psd_diameters,
        add_time_cyclical_features=add_time_cyclical_features,
    )
    frame = frame[[*schema.target_cols, *schema.auxiliary_cols]]
    frame.attrs.update(
        frequency=schema.frequency,
        timezone=schema.timezone,
        time_grid_policy=schema.time_grid_policy,
    )
    return frame, schema


def compute_window_starts(n, window_size, stride):
    """Sliding-window start indices; always includes a final tail window."""
    if window_size < 1 or stride < 1:
        raise ValueError("window_size and stride must be positive")
    if stride > window_size:
        raise ValueError("stride cannot exceed window_size because it leaves uncovered rows")
    if n < window_size:
        return []
    starts = list(range(0, n - window_size + 1, stride))
    last_start = n - window_size
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts
