"""Data audit (owner 1): audit the course tables and write the frozen split manifest.

Trains nothing. Reads only `Master_Training_Set.csv` and the two training event tables;
the unlabelled test files are opened solely to check that no `Idx` is shared with training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from classification.data import (DATA_ENCODING, ID_COLUMN, load_events, load_master,
                                 write_split_rows)
from classification.features import MIN_CATEGORY_FREQUENCY
from classification.runner import EVENT_FILES, prepare_dataset


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def event_table_summary(directory: Path) -> dict:
    summary = {}
    for name, (filename, kind) in EVENT_FILES.items():
        frame = load_events(directory / filename, kind)
        rows_per_listing = frame.groupby(ID_COLUMN).size()
        summary[name] = {
            "file": filename,
            "rows": int(len(frame)),
            "listings": int(rows_per_listing.size),
            "events_per_listing_mean": float(rows_per_listing.mean()),
            "events_per_listing_p95": float(rows_per_listing.quantile(0.95)),
            "events_per_listing_max": int(rows_per_listing.max()),
            "columns": list(frame.columns),
        }
    return summary


def column_statistics(frame: pd.DataFrame, roles: dict[str, str], declared: dict[str, str]) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        series = frame[column]
        row = {
            "column": column,
            "role": roles.get(column, "?"),
            "declared": declared.get(column, "Undeclared"),
            "parsed_dtype": str(series.dtype),
            "missing_rate": float(series.isna().mean()),
            "n_unique": int(series.nunique(dropna=True)),
            "mean": np.nan, "std": np.nan, "min": np.nan,
            "p25": np.nan, "p50": np.nan, "p75": np.nan, "max": np.nan,
        }
        numeric = pd.api.types.is_numeric_dtype(series)
        values = pd.to_numeric(series, errors="coerce") if numeric else None
        if values is not None:
            clean = values.dropna()
            if len(clean):
                row.update({
                    "mean": float(clean.mean()),
                    "std": float(clean.std()),
                    "min": float(clean.min()),
                    "p25": float(clean.quantile(0.25)),
                    "p50": float(clean.quantile(0.50)),
                    "p75": float(clean.quantile(0.75)),
                    "max": float(clean.max()),
                })
            row["n_negative"] = int((clean < 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_class_balance(target: np.ndarray, path: Path) -> None:
    counts = np.bincount(target.astype(int), minlength=2)
    figure, axes = plt.subplots(figsize=(4.4, 3.6))
    bars = axes.bar(["good (0)", "default (1)"], counts, color=["#4C72B0", "#C44E52"])
    for bar, count in zip(bars, counts):
        axes.text(bar.get_x() + bar.get_width() / 2, count, f"{count}\n{count / counts.sum():.2%}",
                  ha="center", va="bottom", fontsize=9)
    axes.set_ylabel("listings")
    axes.set_ylim(0, counts.max() * 1.18)
    axes.set_title("Target balance (training table)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_missing(frame: pd.DataFrame, path: Path, top: int = 20) -> None:
    missing = frame.isna().mean().sort_values(ascending=False).head(top)[::-1]
    figure, axes = plt.subplots(figsize=(6.4, 0.28 * len(missing) + 1.2))
    axes.barh(missing.index.astype(str), missing.values, color="#8C8C8C")
    axes.set_xlabel("missing share")
    axes.set_xlim(0, 1)
    axes.set_title(f"Top {len(missing)} columns by missing share")
    for position, value in enumerate(missing.values):
        axes.text(value + 0.01, position, f"{value:.1%}", va="center", fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def holdout_overlap(directory: Path, training_ids: np.ndarray) -> dict:
    """Sanity check on the unlabelled files: no shared listing ids, no stray duplicates."""
    result = {}
    for name, filename in (("master_test", "Master_Test_Set.csv"),
                           ("loginfo_test", "LogInfo_Test_Set.csv"),
                           ("userupdate_test", "Userupdate_Info_Test_Set.csv")):
        path = directory / filename
        ids = pd.read_csv(path, encoding=DATA_ENCODING, usecols=[ID_COLUMN])[ID_COLUMN]
        entry = {
            "rows": int(len(ids)),
            "distinct_ids": int(ids.nunique()),
            "shared_ids_with_training": int(np.isin(ids.to_numpy(), training_ids).sum()),
        }
        if name == "master_test":
            # Event tables legitimately repeat one Idx per event; only the listing table
            # must be one row per loan.
            entry["duplicate_ids"] = int(ids.duplicated().sum())
        result[name] = entry
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="dataset_risk")
    parser.add_argument("--output", default="outputs/data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--events", nargs="*", default=["log", "update"])
    args = parser.parse_args()

    directory = Path(args.data_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    prepared = prepare_dataset(directory, seed=args.seed, val_fraction=args.val_fraction,
                               test_fraction=args.test_fraction, events=tuple(args.events))
    design = prepared.dataset.frame
    target = prepared.dataset.target
    raw_master = load_master(directory / "Master_Training_Set.csv")

    split_rows = write_split_rows(prepared.split)
    split_rows.to_csv(output / "split.csv", index=False, encoding="utf-8")

    roles = {}
    for column in prepared.columns.numerical:
        roles[column] = "numeric"
    for column in prepared.columns.categorical:
        roles[column] = "categorical"
    statistics = column_statistics(design, roles, prepared.types.declared)
    statistics.to_csv(output / "feature_statistics.csv", index=False, encoding="utf-8")

    missing = design.isna().mean()
    counts = np.bincount(target.astype(int), minlength=2)
    audit = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "sources": {
            "files": {name: {"path": str(path), "sha256": sha256_of(Path(path))}
                      for name, path in prepared.sources.items()},
            "encoding": DATA_ENCODING,
            "description": "course data: one row per loan listing; target = 1 means default",
        },
        "tables": {
            "master_training": {"rows": int(len(raw_master)),
                                "feature_columns": int(raw_master.n_features),
                                "id_unique": bool(pd.Index(raw_master.ids).is_unique)},
            "events": event_table_summary(directory),
        },
        "target": {
            "n_good": int(counts[0]),
            "n_default": int(counts[1]),
            "positive_rate": float(target.mean()),
            "imbalance_ratio": float(counts[0] / counts[1]),
        },
        "columns": prepared.columns.report(),
        "design_matrix": {
            "rows": int(design.shape[0]),
            "columns": int(design.shape[1]),
            "columns_with_missing": int((missing > 0).sum()),
            "rows_with_missing": int(design.isna().any(axis=1).sum()),
            "min_category_frequency": MIN_CATEGORY_FREQUENCY,
        },
        "missings": {
            "top": {str(k): float(v) for k, v in missing.sort_values(ascending=False).head(10).items()},
            "columns_above_50_percent": [str(c) for c in missing[missing > 0.5].index],
        },
        "split": {
            **prepared.split.summary(),
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
        },
        "holdout_check": holdout_overlap(directory, raw_master.ids),
        "training_rows_field": "see split.csv (row is 1-based in Master_Training_Set.csv)",
    }

    (output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_class_balance(target, output / "class_balance.png")
    plot_missing(design, output / "missing_rate.png")

    print(f"master: {len(raw_master)} rows x {raw_master.n_features} features, "
          f"positive rate {target.mean():.4f}")
    print(f"design matrix: {design.shape[0]} rows x {design.shape[1]} columns "
          f"(numeric {len(prepared.columns.numerical)}, "
          f"categorical {len(prepared.columns.categorical)})")
    for name, part in prepared.split.summary()["parts"].items():
        print(f"  {name:10s} n={part['n_rows']:6d} positives={part['n_positive']:5d}")
    print(f"wrote {output / 'audit.json'}")
    print(f"wrote {output / 'feature_statistics.csv'}")


if __name__ == "__main__":
    main()
