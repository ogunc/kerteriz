"""Tabular data sources: CSV and Parquet files read into pandas DataFrames."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "DataSourceError",
    "load_column",
    "load_table",
    "table_column",
]

SUPPORTED_EXTENSIONS = (".csv", ".parquet", ".pq")


class DataSourceError(ValueError):
    """A data source cannot be read or lacks a requested column."""


def load_table(path: str | PathLike[str]) -> pd.DataFrame:
    """Read a CSV or Parquet file into a DataFrame, choosing the reader by file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataSourceError(
            f"unsupported data file extension {p.suffix or '(none)'!r} for {p}; "
            f"supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if not p.is_file():
        raise DataSourceError(f"data file not found: {p}")
    try:
        if ext == ".csv":
            return pd.read_csv(p)
        return pd.read_parquet(p)
    except Exception as exc:  # pragma: no cover - reader specific failures
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc


def table_column(table: pd.DataFrame, column: str, path: str | PathLike[str]) -> np.ndarray:
    """Return one numeric column of an already loaded table as a float array.

    ``path`` is only used in error messages.
    """
    if column not in table.columns:
        available = ", ".join(map(str, table.columns))
        raise DataSourceError(
            f"column {column!r} not found in {Path(path)}; available columns: {available}"
        )
    try:
        return table[column].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise DataSourceError(f"column {column!r} in {Path(path)} is not numeric") from None


def load_column(path: str | PathLike[str], column: str) -> np.ndarray:
    """Read one numeric column of a CSV or Parquet file as a float array."""
    return table_column(load_table(path), column, path)
