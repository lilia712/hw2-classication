"""Direction C entry point: train the reused LightGBM candidate on the shared split."""
from __future__ import annotations

import argparse
from pathlib import Path

from classification.runner import add_data_arguments, prepare_dataset, run_route

from .model import VARIANTS, build_model, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--output", default="outputs/boosting")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    prepared = prepare_dataset(args.data_dir, seed=args.seed, val_fraction=args.val_fraction,
                               test_fraction=args.test_fraction, events=tuple(args.events))
    output = Path(args.output)
    results = []
    for variant in args.variants:
        config = load_config()
        metadata = {
            "route": "boosting",
            "model": config["model"],
            "parameters": config["parameters"],
            "provenance": {"source": config["source"], "adapted": config["adapted_changes"]},
            "events": list(prepared.events),
            "design_columns": int(prepared.dataset.frame.shape[1]),
            "sources": prepared.sources,
        }
        result = run_route(f"boosting-{variant}", build_model(prepared.columns, variant=variant),
                           prepared.split, variant=variant, threshold=args.threshold,
                           output_dir=output / variant, metadata=metadata)
        results.append(result)
        metrics = result.metrics
        print(f"{result.name:22s} acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
              f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
