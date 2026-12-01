"""Candidate 1 loader for the frozen preprocessing export in `outputs/data`.

The data owner (1 号) ships `processed_{train,validation,test}.csv`: already imputed,
one-hot encoded (978 columns) and deliberately **not** scaled. The shared `runner` still
expects raw frames plus an in-pipeline preprocessor, so this module packs the export into the
same `BinaryDataset` / `StratifiedSplit` objects that `runner.run_route` consumes -- no
behaviour is duplicated, only the loading is.

Rows are concatenated in train / validation / test order, so the positional indices below are
exactly the split that produced the three files (70 / 15 / 15, `seed=42`). Nothing is
re-split and nothing is re-fitted here.

`load_processed()` is small and dependency-free on purpose: 0 号 can reuse it from the final
route once the export replaces `prepare_dataset`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from classification.data import BinaryDataset, StratifiedSplit

PARTS = ("train", "validation", "test")
KEY_COLUMNS = ("Idx", "target")


def load_processed(directory="outputs/data"):
    """Return `(StratifiedSplit, info)` for `processed_<part>.csv`."""
    directory = Path(directory)
    frames, targets, ids, sizes = [], [], [], {}

    for part in PARTS:
        path = directory / f"processed_{part}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; run `python -m classification.experiments.data.preprocess` first")
        table = pd.read_csv(path)
        missing = set(KEY_COLUMNS) - set(table.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        ids.append(table["Idx"].to_numpy())
        targets.append(table["target"].to_numpy())
        frames.append(table.drop(columns=list(KEY_COLUMNS)).astype(np.float32))
        sizes[part] = len(table)

    columns = list(frames[0].columns)
    for part, frame in zip(PARTS, frames):
        if list(frame.columns) != columns:
            raise ValueError(f"processed_{part}.csv disagrees on feature columns/order")
        if frame.isna().any().any():
            raise ValueError(f"processed_{part}.csv still has missing values; the export must be imputed")

    dataset = BinaryDataset(
        frame=pd.concat(frames, ignore_index=True),
        target=np.concatenate(targets),
        ids=np.concatenate(ids),
        source=str(directory),
    )
    offsets = np.cumsum([0] + [sizes[part] for part in PARTS])
    split = StratifiedSplit(
        dataset,
        train=np.arange(offsets[0], offsets[1]),
        validation=np.arange(offsets[1], offsets[2]),
        test=np.arange(offsets[2], offsets[3]),
        seed=42,
    )
    info = {
        "source": str(directory),
        "parts": sizes,
        "feature_count": len(columns),
        "dtype": "float32",
        "scaled": False,
        "note": "encoded by 1 号's preprocessor fitted on the training part; same-day event rows already excluded",
    }
    return split, info
