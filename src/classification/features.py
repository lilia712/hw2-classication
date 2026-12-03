"""Row-local feature construction and the shared preprocessing contract.

Two deliberate rules:

1. Per-listing aggregates (`log_*`, `uu_*`) only summarise the event rows that share one
   `Idx`, strictly before its listing date. Same-day, future and invalid-date events are
   excluded, matching the frozen preprocessing export's observation-time policy.
   They never use another listing's values, so computing them before or after the split
   gives identical numbers: there is no validation/test leakage.
2. Every *fitted* transformer (imputation, one-hot encoding, scaling) is built here and
   used inside a Pipeline, so scikit-learn fits it on training rows only -- including
   inside each cross-validation fold.

Anything that would need a global statistic (target encoding, frequency encoding over the
whole table) is deliberately absent; such a transform must be fitted inside the Pipeline
so that the test part never contributes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import DATE_COLUMNS, EVENT_DATE_COLUMN, ID_COLUMN, ResolvedColumns

# Categories rarer than this in the *training* fold collapse into one "infrequent" column.
# UserInfo_24 alone has 1963 values (a free-text address); without this cap one-hot
# encoding would add hundreds of near-empty columns.
MIN_CATEGORY_FREQUENCY = 50

LOG_WINDOWS = (7, 30, 90, 180, 365)
UPDATE_WINDOWS = (7, 30)

LOG_DATE_FORMAT = "%Y-%m-%d"
UPDATE_DATE_FORMAT = "%Y/%m/%d"


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse the mixed `2014-02-20` / `2014/02/20` layouts used across the tables."""
    return pd.to_datetime(values, format="mixed", errors="coerce")


def _days_before(listing: pd.Series, moment: pd.Series) -> pd.Series:
    return (listing - moment).dt.days


def _window_counts(days_before: pd.Series, ids: pd.Series, index: pd.Index,
                   windows=LOG_WINDOWS) -> dict[str, pd.Series]:
    """Count events per listing inside `0 <= days_before <= w`, zero-filled."""
    counts: dict[str, pd.Series] = {}
    for window in windows:
        inside = days_before.between(0, window)
        counts[window] = (days_before[inside].groupby(ids[inside]).size()
                          .reindex(index, fill_value=0).astype(np.int32))
    return counts


def aggregate_loginfo(log: pd.DataFrame) -> pd.DataFrame:
    """One row per `Idx`: login volume, recency, rhythm and recent activity share."""
    frame = pd.DataFrame({
        ID_COLUMN: log[ID_COLUMN].to_numpy(),
        "login_date": _parse_dates(log["LogInfo3"]),
        "listing_date": _parse_dates(log[EVENT_DATE_COLUMN]),
        "code": log["LogInfo1"].to_numpy(),
        "category": log["LogInfo2"].to_numpy(),
    })
    frame = frame.loc[
        frame["listing_date"].notna() & frame["login_date"].notna()
        & (frame["login_date"] < frame["listing_date"])
    ].reset_index(drop=True)

    frame["days_before"] = _days_before(frame["listing_date"], frame["login_date"])
    grouped = frame.groupby(ID_COLUMN, sort=True)
    index = grouped.size().index
    out = pd.DataFrame(index=index)
    out.index.name = ID_COLUMN

    out["log_events"] = grouped.size().astype(np.int32)
    out["log_codes"] = grouped["code"].nunique().astype(np.int16)
    out["log_categories"] = grouped["category"].nunique().astype(np.int16)
    out["log_days"] = grouped["login_date"].nunique().astype(np.int16)
    out["log_span"] = (grouped["login_date"].max() - grouped["login_date"].min()).dt.days.astype(float)
    out["log_last"] = grouped["days_before"].min().astype(float)
    out["log_first"] = grouped["days_before"].max().astype(float)
    out["log_days_per_event"] = out["log_events"] / out["log_days"].clip(lower=1)
    out["log_events_per_day"] = out["log_events"] / (out["log_span"] + 1)
    out["log_weekend_share"] = (
        frame["login_date"].dt.dayofweek.ge(5).groupby(frame[ID_COLUMN]).mean().reindex(index))

    ordered = frame.sort_values([ID_COLUMN, "login_date"], kind="stable")
    gap = ordered.groupby(ID_COLUMN)["login_date"].diff().dt.days
    gaps = gap.groupby(ordered[ID_COLUMN]).agg(["mean", "std", "max"])
    gaps.columns = ["log_gap_mean", "log_gap_std", "log_gap_max"]
    out = out.join(gaps)

    for window, values in _window_counts(frame["days_before"], frame[ID_COLUMN],
                                         index, LOG_WINDOWS).items():
        out[f"log_n_{window}d"] = values
        out[f"log_share_{window}d"] = values / out["log_events"]

    recent = [f"log_n_{window}d" for window in LOG_WINDOWS]
    out["log_recent_ratio"] = out[recent[0]] / out[recent[-1]].clip(lower=1)
    return out


def aggregate_userupdate(update: pd.DataFrame) -> pd.DataFrame:
    """One row per `Idx`: how often, how widely and how recently the profile was edited."""
    frame = pd.DataFrame({
        ID_COLUMN: update[ID_COLUMN].to_numpy(),
        "update_date": _parse_dates(update["UserupdateInfo2"]),
        "listing_date": _parse_dates(update[EVENT_DATE_COLUMN]),
        "field": update["UserupdateInfo1"].astype(str).str.strip().str.lower().to_numpy(),
    })
    frame = frame.loc[
        frame["listing_date"].notna() & frame["update_date"].notna()
        & (frame["update_date"] < frame["listing_date"])
    ].reset_index(drop=True)

    frame["days_before"] = _days_before(frame["listing_date"], frame["update_date"])
    grouped = frame.groupby(ID_COLUMN, sort=True)
    index = grouped.size().index
    out = pd.DataFrame(index=index)
    out.index.name = ID_COLUMN

    out["uu_events"] = grouped.size().astype(np.int32)
    out["uu_fields"] = grouped["field"].nunique().astype(np.int16)
    out["uu_days"] = grouped["update_date"].nunique().astype(np.int16)
    out["uu_span"] = (grouped["update_date"].max() - grouped["update_date"].min()).dt.days.astype(float)
    out["uu_last"] = grouped["days_before"].min().astype(float)
    out["uu_first"] = grouped["days_before"].max().astype(float)
    for window, values in _window_counts(frame["days_before"], frame[ID_COLUMN],
                                         index, UPDATE_WINDOWS).items():
        out[f"uu_n_{window}d"] = values
    return out


def assemble_features(frame: pd.DataFrame, ids, *, log: pd.DataFrame | None = None,
                      update: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join the row-local event aggregates onto the Master rows, preserving row order."""
    ids = np.asarray(ids)
    if len(frame) != len(ids):
        raise ValueError("frame and ids must have the same length")
    if pd.Index(ids).has_duplicates:
        raise ValueError(f"duplicate {ID_COLUMN} values")

    base = frame.copy()
    base.index = pd.Index(ids, name=ID_COLUMN)
    blocks = []
    if log is not None:
        blocks.append(aggregate_loginfo(log))
    if update is not None:
        blocks.append(aggregate_userupdate(update))
    if blocks:
        base = base.join(blocks, how="left")

    out = base.reset_index(drop=True)
    if out.shape[0] != len(frame):
        raise RuntimeError("event join changed the row count")
    if list(out.columns[:frame.shape[1]]) != list(frame.columns):
        raise RuntimeError("event join reordered the Master columns")
    return out


def build_preprocessor(columns: ResolvedColumns, *, scale: bool = False,
                       min_frequency: int = MIN_CATEGORY_FREQUENCY) -> ColumnTransformer:
    """Return an unfitted preprocessor for the resolved numeric/categorical blocks.

    `scale=True` is for linear models and distances; trees do not need it.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency,
                                 sparse_output=True, dtype=np.float32)),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), list(columns.numerical)),
            ("categorical", Pipeline(categorical_steps), list(columns.categorical)),
        ],
        remainder="drop",
        # Keep the encoded matrix sparse: a few hundred one-hot columns on a dense
        # float64 block would cost ~150 MB for this dataset.
        sparse_threshold=1.0,
    )


def describe_columns(columns: ResolvedColumns) -> dict:
    """Small serialisable summary for `metrics.json` and the analysis docs."""
    return {
        "n_numerical": len(columns.numerical),
        "n_categorical": len(columns.categorical),
        "dates_dropped": list(columns.dates),
        "undeclared_treated_by_dtype": list(columns.undeclared),
        "min_category_frequency": MIN_CATEGORY_FREQUENCY,
        "scaled": None,  # filled by the caller's route
    }
