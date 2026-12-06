"""Shared reading, column metadata and stratified splits for the HW2 classification task.

Design rule: this module reads and splits, but never *learns* anything from the data.
Imputation, encoding and scaling live in `classification.features.build_preprocessor`
inside a scikit-learn Pipeline, so a validation/test row or a cross-validation fold can
never contribute a fitted statistic.

The three tables follow the course data description:

* Master       -- one row per loan listing, 226 feature columns plus `target`
* LogInfo      -- many login rows per `Idx`
* Userupdate   -- many profile-edit rows per `Idx`
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.model_selection import train_test_split

ID_COLUMN = "Idx"
TARGET_COLUMN = "target"
DATA_ENCODING = "gbk"

_EXPORT_KEYS = (ID_COLUMN, TARGET_COLUMN)
_EXPORT_PARTS = ("train", "validation", "test")

# `ListingInfo` is declared Numerical by the course variable dictionary but holds
# "2014/3/5" strings; it is treated as a date and never fed to a model as a number.
DATE_COLUMNS = ("ListingInfo",)

# The CSV headers disagree about capitalisation: LogInfo writes `Listinginfo1`,
# Userupdate writes `ListingInfo1`. Both are read as `ListingInfo1`.
EVENT_DATE_COLUMN = "ListingInfo1"

_EVENT_SCHEMAS = {
    "loginfo": ("Idx", EVENT_DATE_COLUMN, "LogInfo1", "LogInfo2", "LogInfo3"),
    "userupdate": ("Idx", EVENT_DATE_COLUMN, "UserupdateInfo1", "UserupdateInfo2"),
}

_MISSING_VALUES = ("", " ", "null", "NULL", "NaN", "nan")


@dataclass(frozen=True)
class ColumnTypes:
    """The course variable dictionary (`var_info.csv`), name -> declared type."""

    declared: dict[str, str]

    def __post_init__(self) -> None:
        allowed = {"Index", "Categorical", "Numerical"}
        unknown = sorted(set(self.declared.values()) - allowed)
        if unknown:
            raise ValueError(f"unsupported declared types: {unknown}")


@dataclass(frozen=True)
class ResolvedColumns:
    """Column groups after reconciling the declared types with the parsed dtypes."""

    numerical: tuple[str, ...]
    categorical: tuple[str, ...]
    dates: tuple[str, ...]
    undeclared: tuple[str, ...]
    mismatches: tuple[tuple[str, str, str], ...]

    def report(self) -> dict:
        return {
            "n_numerical": len(self.numerical),
            "n_categorical": len(self.categorical),
            "dates": list(self.dates),
            "undeclared": list(self.undeclared),
            "declared_vs_parsed_mismatches": [
                {"column": c, "declared": d, "parsed": p} for c, d, p in self.mismatches
            ],
        }


@dataclass
class BinaryDataset:
    """Labelled rows: feature frame (no Idx, no target), binary target and row ids."""

    frame: pd.DataFrame
    target: np.ndarray
    ids: np.ndarray
    source: str = "memory"

    def __post_init__(self) -> None:
        frame = self.frame
        target = np.asarray(self.target).ravel()
        ids = np.asarray(self.ids).ravel()
        if frame.ndim != 2 or not len(frame):
            raise ValueError(f"{self.source}: expected a nonempty 2-D feature frame")
        if len(target) != len(frame) or len(ids) != len(frame):
            raise ValueError(f"{self.source}: frame, target and ids must have the same length")
        if TARGET_COLUMN in frame.columns or ID_COLUMN in frame.columns:
            raise ValueError(f"{self.source}: feature frame must not contain the target or Idx")
        if not np.isin(target, (0, 1)).all():
            raise ValueError(f"{self.source}: target must contain only 0 and 1")
        if pd.Index(ids).has_duplicates:
            raise ValueError(f"{self.source}: duplicate {ID_COLUMN} values")
        if not isinstance(frame.index, pd.RangeIndex) or frame.index.start != 0:
            raise ValueError(f"{self.source}: feature frame must use a 0-based RangeIndex")
        self.target = target.astype(np.int8)
        self.ids = ids

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def n_features(self) -> int:
        return self.frame.shape[1]

    @property
    def positive_rate(self) -> float:
        return float(self.target.mean())

    def replace_frame(self, frame: pd.DataFrame) -> "BinaryDataset":
        """Swap the feature frame for an enriched one; row order and length must match."""
        if len(frame) != len(self):
            raise ValueError(f"{self.source}: replacement frame changed the row count")
        if not isinstance(frame.index, pd.RangeIndex) or frame.index.start != 0:
            raise ValueError(f"{self.source}: replacement frame must use a 0-based RangeIndex")
        return replace(self, frame=frame)


@dataclass
class UnlabelledDataset:
    """Rows without a target, e.g. `Master_Test_Set.csv` for an optional submission."""

    frame: pd.DataFrame
    ids: np.ndarray
    source: str = "memory"

    def __post_init__(self) -> None:
        if TARGET_COLUMN in self.frame.columns:
            raise ValueError(f"{self.source}: unlabelled data must not contain {TARGET_COLUMN}")
        if len(self.frame) != len(self.ids) or not len(self.frame):
            raise ValueError(f"{self.source}: frame and ids must have the same nonzero length")
        if pd.Index(self.ids).has_duplicates:
            raise ValueError(f"{self.source}: duplicate {ID_COLUMN} values")


@dataclass(frozen=True)
class DataPart:
    name: str
    frame: pd.DataFrame
    target: np.ndarray
    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.frame)


@dataclass(frozen=True)
class ExportSplit:
    """The export's existing partitions, with no synthetic combined dataset."""

    _parts: dict[str, DataPart]
    seed: int = 42

    def part(self, name: str) -> DataPart:
        if name not in _EXPORT_PARTS:
            raise ValueError(f"unknown processed export part: {name!r}")
        if name not in self._parts:
            raise ValueError(
                f"processed export part {name!r} was not loaded; "
                "use load_processed(..., include_test=True) for final evaluation"
            )
        return self._parts[name]

    def summary(self) -> dict:
        return {
            "seed": self.seed,
            "loaded_parts": list(self._parts),
            "parts": {
                name: {
                    "n_rows": len(part),
                    "n_positive": int(part.target.sum()),
                    "positive_rate": float(part.target.mean()),
                }
                for name, part in self._parts.items()
            },
        }


@dataclass(frozen=True)
class PreparedExport:
    split: ExportSplit
    info: dict
    columns: None = None


@dataclass(frozen=True)
class StratifiedSplit:
    """Positional indices into `dataset`; every part is disjoint and covers all rows."""

    dataset: BinaryDataset
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    seed: int = 42

    def __post_init__(self) -> None:
        index = np.arange(len(self.dataset))
        parts = {"train": self.train, "validation": self.validation, "test": self.test}
        for name, part in parts.items():
            if part.size == 0:
                raise ValueError(f"{name} part is empty")
            if np.unique(part).size != part.size:
                raise ValueError(f"{name} part contains duplicate rows")
            if part.min() < 0 or part.max() >= len(self.dataset):
                raise ValueError(f"{name} part is out of range")
        if sum(part.size for part in parts.values()) != index.size:
            raise ValueError("train/validation/test do not cover every row exactly once")

    def part(self, name: str) -> DataPart:
        if name not in {"train", "validation", "test"}:
            raise ValueError(f"unknown split part: {name!r}")
        positions = getattr(self, name)
        return DataPart(
            name=name,
            frame=self.dataset.frame.iloc[positions].reset_index(drop=True),
            target=self.dataset.target[positions],
            ids=self.dataset.ids[positions],
        )

    def parts(self) -> dict[str, DataPart]:
        return {name: self.part(name) for name in ("train", "validation", "test")}

    def summary(self) -> dict:
        rows = {}
        for name, part in self.parts().items():
            rows[name] = {
                "n_rows": int(len(part)),
                "n_positive": int(part.target.sum()),
                "positive_rate": float(part.target.mean()),
            }
        return {"seed": self.seed, "parts": rows}


def read_table(path) -> pd.DataFrame:
    """Read one course CSV (GBK encoded, no thousands separators)."""
    return pd.read_csv(
        path,
        encoding=DATA_ENCODING,
        low_memory=False,
        na_values=list(_MISSING_VALUES),
        keep_default_na=True,
    )


def load_column_types(path) -> ColumnTypes:
    """Read `var_info.csv` (变量名称, 变量类型)."""
    table = pd.read_csv(path, encoding="utf-8-sig")
    expected = ["变量名称", "变量类型"]
    if list(table.columns[:2]) != expected:
        raise ValueError(f"{path}: expected header {expected}, got {list(table.columns)}")
    declared = {str(name).strip(): str(kind).strip() for name, kind in
                zip(table["变量名称"], table["变量类型"])}
    return ColumnTypes(declared)


def load_master(path) -> BinaryDataset:
    """Read `Master_Training_Set.csv`: 227 feature columns, `target` and `Idx`."""
    frame = read_table(path)
    missing = [c for c in (ID_COLUMN, TARGET_COLUMN) if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    ids = frame.pop(ID_COLUMN).to_numpy()
    if pd.Index(ids).has_duplicates:
        raise ValueError(f"{path}: duplicate {ID_COLUMN} values")
    target = pd.to_numeric(frame.pop(TARGET_COLUMN), errors="raise").to_numpy()
    return BinaryDataset(frame.reset_index(drop=True), target, ids, str(path))


def load_master_unlabelled(path) -> UnlabelledDataset:
    """Read `Master_Test_Set.csv`, which has no `target` column."""
    frame = read_table(path)
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"{path}: missing {ID_COLUMN}")
    ids = frame.pop(ID_COLUMN).to_numpy()
    return UnlabelledDataset(frame.reset_index(drop=True), ids, str(path))


def load_events(path, kind: str) -> pd.DataFrame:
    """Read one event table and normalise its header capitalisation."""
    if kind not in _EVENT_SCHEMAS:
        raise ValueError(f"unknown event table: {kind!r}")
    frame = read_table(path)
    lookup = {str(column).lower(): column for column in frame.columns}
    rename = {}
    for wanted in _EVENT_SCHEMAS[kind]:
        actual = lookup.get(wanted.lower())
        if actual is None:
            raise ValueError(f"{path}: missing column {wanted} (found {list(frame.columns)})")
        if actual != wanted:
            rename[actual] = wanted
    frame = frame.rename(columns=rename)
    if frame.columns.duplicated().any():
        raise ValueError(f"{path}: duplicated columns after header normalisation")
    if frame[ID_COLUMN].isna().any():
        raise ValueError(f"{path}: missing {ID_COLUMN} values")
    return frame.reset_index(drop=True)


def resolve_columns(frame: pd.DataFrame, types: ColumnTypes) -> ResolvedColumns:
    """Split columns into numerical / categorical / date, recording declared-type gaps.

    The declared type wins unless the parsed dtype cannot support it; every conflict is
    returned instead of failing, so `experiments/data` can report it and the model routes
    still get a usable split.
    """
    numerical: list[str] = []
    categorical: list[str] = []
    dates: list[str] = []
    undeclared: list[str] = []
    mismatches: list[tuple[str, str, str]] = []

    for column in frame.columns:
        series = frame[column]
        declared = types.declared.get(column)

        if column in DATE_COLUMNS:
            dates.append(column)
            mismatches.append((column, declared or "Undeclared", "date"))
            continue

        if declared == "Numerical":
            if is_numeric_dtype(series) or is_bool_dtype(series):
                numerical.append(column)
            else:
                categorical.append(column)
                mismatches.append((column, declared, str(series.dtype)))
            continue

        if declared == "Categorical":
            categorical.append(column)
            continue

        if declared is None:
            undeclared.append(column)
            (numerical if is_numeric_dtype(series) else categorical).append(column)
            continue

        # `Index` or any other declared kind cannot be a feature.
        raise ValueError(f"column {column!r} is declared {declared!r} and cannot be a feature")

    return ResolvedColumns(tuple(numerical), tuple(categorical), tuple(dates),
                           tuple(undeclared), tuple(mismatches))


def make_split(dataset: BinaryDataset, *, seed: int = 42,
               val_fraction: float = 0.15, test_fraction: float = 0.15) -> StratifiedSplit:
    """Stratified train/validation/test split; the test part is final evaluation only.

    Two nested `train_test_split` calls keep the positive rate of every part within one
    sample of the whole, which matters because only ~7.3 % of listings default.
    """
    for name, value in (("val_fraction", val_fraction), ("test_fraction", test_fraction)):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if val_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must leave a nonempty training part")
    if len(np.unique(dataset.target)) != 2:
        raise ValueError("target must contain both classes to be stratified")

    positions = np.arange(len(dataset))
    remainder, test = train_test_split(
        positions, test_size=test_fraction, stratify=dataset.target, random_state=seed)
    train, validation = train_test_split(
        remainder, test_size=val_fraction / (1.0 - test_fraction),
        stratify=dataset.target[remainder], random_state=seed)

    return StratifiedSplit(dataset, np.sort(train), np.sort(validation), np.sort(test), seed)


def write_split_rows(split: StratifiedSplit) -> pd.DataFrame:
    """One row per listing, in dataset order: id, part, 1-based source row."""
    part_of = np.empty(len(split.dataset), dtype=object)
    for name in ("train", "validation", "test"):
        part_of[getattr(split, name)] = name
    return pd.DataFrame({
        "id": split.dataset.ids,
        "part": part_of,
        "row": np.arange(1, len(split.dataset) + 1),
        "target": split.dataset.target,
    })


def _read_export_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; obtain the team's frozen preprocessing export first"
        )
    # pandas mangles duplicate headers before exposing .columns; inspect the original
    # header so a malformed export cannot silently become a different feature schema.
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(header) != len(set(header)):
        raise ValueError(f"{path}: duplicate columns in CSV header")
    return pd.read_csv(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_processed(directory="outputs/data", *, include_test=False) -> PreparedExport:
    """Read frozen float32 exports without fitting or repartitioning.

    Development opens train and validation only. Final evaluation must explicitly
    request include_test=True. The unlabelled export is never read here.
    """
    directory = Path(directory)
    manifest_path = directory / "split.csv"
    manifest = _read_export_csv(manifest_path)
    missing = {"id", "part", "target"} - set(manifest.columns)
    if missing:
        raise ValueError(f"{manifest_path}: missing columns {sorted(missing)}")
    if manifest["id"].isna().any() or manifest["id"].duplicated().any():
        raise ValueError(f"{manifest_path}: manifest IDs must be nonmissing and unique")
    if not manifest["part"].isin(_EXPORT_PARTS).all():
        raise ValueError(f"{manifest_path}: unknown or missing part assignments")
    if not manifest["target"].isin((0, 1)).all():
        raise ValueError(f"{manifest_path}: target must contain only binary labels 0 and 1")

    names = _EXPORT_PARTS if include_test else _EXPORT_PARTS[:2]
    parts, source_hashes = {}, {}
    feature_columns = None
    seen_ids = set()
    for name in names:
        path = directory / f"processed_{name}.csv"
        table = _read_export_csv(path)
        missing = set(_EXPORT_KEYS) - set(table.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if table.empty:
            raise ValueError(f"{path}: processed export part must be nonempty")
        ids = table["Idx"].to_numpy()
        if table["Idx"].isna().any():
            raise ValueError(f"{path}: Idx must not contain missing values")
        if table["Idx"].duplicated().any():
            raise ValueError(f"{path}: duplicate Idx values")
        if seen_ids.intersection(ids):
            raise ValueError(f"{path}: Idx values overlap another loaded part")
        seen_ids.update(ids)
        target = table["target"].to_numpy()
        if not np.isin(target, (0, 1)).all():
            raise ValueError(f"{path}: target must contain only binary labels 0 and 1")
        features = table.drop(columns=list(_EXPORT_KEYS))
        if not len(features.columns):
            raise ValueError(f"{path}: processed export has no feature columns")
        if feature_columns is None:
            feature_columns = list(features.columns)
        elif list(features.columns) != feature_columns:
            raise ValueError(f"{path}: feature columns/order differs from the training export")
        try:
            # Preserve the existing export parse-then-cast representation.
            frame = features.astype(np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}: features must be numeric float32 export values") from error
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"{path}: features must be finite, with no NaN or infinity")
        parts[name] = DataPart(name, frame, target.astype(np.int8), ids)
        source_hashes[path.name] = _sha256(path)

    for name, part in parts.items():
        expected = manifest.loc[manifest["part"].eq(name), ["id", "target"]]
        if not np.array_equal(part.ids, expected["id"].to_numpy()):
            raise ValueError(f"processed_{name}.csv: Idx/order differs from split.csv for {name!r}")
        if not np.array_equal(part.target, expected["target"].to_numpy()):
            raise ValueError(f"processed_{name}.csv: target differs from split.csv for {name!r}")
    source_hashes[manifest_path.name] = _sha256(manifest_path)
    info = {
        "source": str(directory),
        "input_kind": "processed_export",
        "feature_count": len(feature_columns),
        "dtype": "float32",
        "loaded_parts": list(parts),
        "parts": {name: len(part) for name, part in parts.items()},
        "source_hashes": source_hashes,
        "scaled": False,
        "preprocessing": "frozen team export; no preprocessing is fitted or repeated by this loader",
    }
    return PreparedExport(split=ExportSplit(parts), info=info)
