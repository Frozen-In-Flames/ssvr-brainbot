"""Command-line interface for SSVR BrainBot.

Runs the same pipeline as the GUI, so recorded demo runs and tests work
headless. Example:

    python -m brainbot.cli --generate-demo demo/demo.csv
    python -m brainbot.cli --csv demo/demo.csv --save-models demo/models.pkl
    python -m brainbot.cli --csv demo/demo.csv --negative-control

This is NOT a medical device. It works on recorded CSV data only and
never outputs a clinical score.
"""

import argparse
import json
import sys

import numpy as np

from . import models as model_defs
from . import pipeline, synthetic


def _print_metrics(result):
    reg = result["regression_metrics"]
    clf = result["classification_metrics"]
    print(f"Regression ({result['regression_model_name']}): "
          f"MSE={reg['mse']:.4f} R-squared={reg['r2']:.4f}")
    print(f"Classification ({result['classification_model_name']}): "
          f"accuracy={clf['accuracy']:.4f} precision={clf['precision']:.4f} "
          f"recall={clf['recall']:.4f} F1={clf['f1']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="brainbot",
        description="SSVR BrainBot: parallel regression and classification "
                    "on EEG and behavioral features from recorded CSV data. "
                    "Research workbench only, not a medical device.",
    )
    parser.add_argument("--csv", help="Input CSV file with EEG and behavioral data")
    parser.add_argument("--fs", type=float, default=100.0,
                        help="Sampling rate in Hz (default 100)")
    parser.add_argument("--features", default="all",
                        help="Comma-separated feature families to use: "
                             "power,entropy,complexity,connectivity, or all")
    parser.add_argument("--regression", default="linear",
                        choices=model_defs.REGRESSION_MODELS,
                        help="Regression model (default linear)")
    parser.add_argument("--classification", default="logistic",
                        choices=model_defs.CLASSIFICATION_MODELS,
                        help="Classification model (default logistic)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Fixed random seed (default 42)")
    parser.add_argument("--test-size", type=float, default=0.25,
                        help="Test fraction (default 0.25)")
    parser.add_argument("--generate-demo", metavar="PATH",
                        help="Write a seeded synthetic demo CSV to PATH and exit")
    parser.add_argument("--save-models", metavar="PATH",
                        help="Save trained models to PATH with pickle")
    parser.add_argument("--load-models", metavar="PATH",
                        help="Reload models from PATH and verify predictions match")
    parser.add_argument("--negative-control", action="store_true",
                        help="Shuffle labels and targets before training")
    parser.add_argument("--permute-features", action="store_true",
                        help="Permute feature columns before training")
    parser.add_argument("--json", action="store_true",
                        help="Print the result as JSON")
    args = parser.parse_args(argv)

    if args.generate_demo:
        path, n_epochs, n_samples = synthetic.generate_demo_csv(
            args.generate_demo, seed=args.seed
        )
        print(f"Wrote demo CSV: {path} ({n_epochs} epochs, {n_samples} samples)")
        return 0

    if not args.csv:
        parser.error("--csv is required unless --generate-demo is given")

    df = pipeline.load_csv(args.csv)
    selected = None
    if args.features != "all":
        selected = {f.strip() for f in args.features.split(",") if f.strip()}
    result = pipeline.run_pipeline(
        df,
        fs=args.fs,
        selected_features=selected,
        regression_model=args.regression,
        classification_model=args.classification,
        seed=args.seed,
        test_size=args.test_size,
        shuffle_labels=args.negative_control,
        permute_features=args.permute_features,
    )
    if result.get("stopped"):
        print("Run stopped.")
        return 130

    if args.json:
        out = {
            "regression_model": result["regression_model_name"],
            "classification_model": result["classification_model_name"],
            "seed": result["seed"],
            "test_size": result["test_size"],
            "n_features": len(result["feature_names"]),
            "regression_metrics": result["regression_metrics"],
            "classification_metrics": result["classification_metrics"],
            "model_defaults": model_defs.MODEL_DEFAULTS,
        }
        print(json.dumps(out, indent=2))
    else:
        print(f"Loaded {args.csv}: {len(df)} samples, "
              f"{len(result['features'])} epochs, "
              f"{len(result['feature_names'])} features")
        print(f"Models: regression={args.regression} "
              f"classification={args.classification} seed={args.seed}")
        print("Model defaults: "
              f"MLP hidden_layer_sizes=(100,) max_iter=1000; "
              f"SVR kernel=rbf C=1.0 epsilon=0.1; "
              f"SVC kernel=rbf C=1.0; logistic max_iter=1000")
        _print_metrics(result)

    if args.save_models:
        pipeline.save_models(args.save_models, result)
        print(f"Saved models to {args.save_models}")

    if args.load_models:
        from sklearn.model_selection import train_test_split
        loaded = pipeline.load_models(args.load_models)
        _x_train, x_test, _a, _b, _c, _d = train_test_split(
            result["features"].to_numpy(dtype=float),
            result["labels"], result["targets"],
            test_size=args.test_size, random_state=args.seed,
            stratify=result["labels"],
        )
        match = pipeline.predictions_match(result, loaded, x_test)
        print(f"Reloaded models from {args.load_models}; "
              f"predictions identical after reload: {match}")
        if not match:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
