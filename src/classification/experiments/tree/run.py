"""Direction B entry point: train the reference implementation (tree, then forest)."""
from __future__ import annotations

import argparse
from pathlib import Path

from classification.runner import add_data_arguments, compare_runs, prepare_dataset, run_route

from .model import FOREST_PARAMETERS, TREE_PARAMETERS, VARIANTS, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--output", default="outputs/tree")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="fixed decision threshold; the tuned value comes from experiments/robustness")
    args = parser.parse_args()

    prepared = prepare_dataset(args.data_dir, seed=args.seed, val_fraction=args.val_fraction,
                               test_fraction=args.test_fraction, events=tuple(args.events))
    output = Path(args.output)
    results = []
    for variant in args.variants:
        metadata = {
            "route": "tree",
            "model": "DecisionTreeClassifier" if variant == "baseline" else "RandomForestClassifier",
            "parameters": TREE_PARAMETERS if variant == "baseline" else FOREST_PARAMETERS,
            "events": list(prepared.events),
            "design_columns": int(prepared.dataset.frame.shape[1]),
            "sources": prepared.sources,
        }
        result = run_route(f"tree-{variant}", build_model(prepared.columns, variant=variant),
                           prepared.split, variant=variant, threshold=args.threshold,
                           output_dir=output / variant, metadata=metadata)
        results.append(result)
        metrics = result.metrics
        print(f"{result.name:22s} acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
              f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")

    if len(results) > 1:
        compare_runs(results, output, title="Tree route: single tree vs random forest")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
