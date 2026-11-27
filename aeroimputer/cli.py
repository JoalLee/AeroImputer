"""Command-line entry point for the thesis architecture."""

import argparse
import json
from pathlib import Path

from .contracts import DataSchema
from .outputs import write_imputed_wide_outputs

from .pipeline import (
    InferenceConfig, TrainConfig, fit_multimodal, impute_multimodal,
    inspect_bundle, load_bundle, validate_multimodal_data,
)


def build_parser():
    parser = argparse.ArgumentParser(prog="aeroimputer", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and save an AeroImputer checkpoint.")
    impute = commands.add_parser("impute", help="Fill missing concentrations.")
    validate = commands.add_parser("validate-data", help="Validate hourly input schemas.")
    inspect = commands.add_parser("inspect-bundle", help="Describe an AeroImputer checkpoint.")
    for command in (train, impute, validate):
        command.add_argument("--chem-csv", dest="chemistry", type=Path)
        command.add_argument("--psd-csv", dest="psd", type=Path)
        command.add_argument("--met-csv", dest="meteorology", type=Path)
    train.add_argument("-o", "--output", required=True, type=Path)
    train.add_argument("--train-config", type=Path)
    train.add_argument("--detection-limits", type=Path, help="JSON mapping of Chem columns to MDL in input units.")
    train.add_argument("--holdout-mask", type=Path, help="Boolean .npy aligned to the resolved target schema.")
    for command in (train, impute):
        command.add_argument("--censor-flags", type=Path, help="CSV with timestamp and 0/1 below-MDL flags.")
        command.add_argument("--device")
    for option in ("epochs", "window-size", "stride", "batch-size"):
        train.add_argument(f"--{option}", type=int)
    train.add_argument("--timestamp-col")
    validate.add_argument("--timestamp-col", default="time")
    for command in (impute, inspect):
        command.add_argument("--bundle", required=True, type=Path)
    validate.add_argument("--bundle", type=Path)
    impute.add_argument("--inference-config", type=Path)
    impute.add_argument("--n-mc-samples", type=int)
    impute.add_argument("--stride", type=int)
    impute.add_argument("--query-mask", type=Path, help="Boolean .npy aligned to the resolved target schema.")
    impute.add_argument("-o", "--output", type=Path)
    impute.add_argument("--output-dir", type=Path)
    impute.add_argument("--output-format", choices=("tidy", "wide", "both"), default="tidy")
    return parser


def _config(cls, path, args, names):
    settings = json.loads(path.read_text()) if path is not None else {}
    settings.update({key: getattr(args, key) for key in names if getattr(args, key) is not None})
    return cls(**settings)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect-bundle":
        print(json.dumps(inspect_bundle(args.bundle), indent=2))
        return 0
    inputs = dict(chemistry=args.chemistry, psd=args.psd, meteorology=args.meteorology)
    if args.command == "validate-data":
        report = validate_multimodal_data(**inputs, timestamp_col=args.timestamp_col, bundle=args.bundle)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        config = _config(TrainConfig, args.train_config, args,
                         ("epochs", "window_size", "stride", "batch_size", "timestamp_col", "device"))
        limits = json.loads(args.detection_limits.read_text()) if args.detection_limits else None
        fit_multimodal(**inputs, output=args.output, config=config, detection_limits=limits,
                       censor_flags=args.censor_flags, holdout_mask=args.holdout_mask)
        print(f"Saved {args.output}")
    else:
        if args.output_format in ("wide", "both") and args.output_dir is None:
            parser.error("--output-format wide/both requires --output-dir")
        if args.output_format == "wide" and args.output is not None:
            parser.error("--output is for tidy output")
        config = _config(InferenceConfig, args.inference_config, args, ("stride", "n_mc_samples", "device"))
        output = args.output
        if args.output_dir is not None and output is None and args.output_format != "wide":
            output = args.output_dir / "imputed_tidy.csv"
        if output is None and args.output_format == "tidy":
            parser.error("tidy output requires --output or --output-dir")
        bundle = load_bundle(args.bundle)
        result = impute_multimodal(**inputs, bundle=bundle, output=output, config=config,
                                   censor_flags=args.censor_flags, query_mask=args.query_mask)
        if args.output_format != "tidy":
            write_imputed_wide_outputs(result, args.output_dir, DataSchema.from_dict(bundle["data_schema"]))
        print(f"Imputed {int(result.is_imputed.sum())} of {len(result)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
