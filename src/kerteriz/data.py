"""Tabular data sources: CSV and Parquet files read into pandas DataFrames."""

from __future__ import annotations

from collections.abc import Sequence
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
    "table_columns",
]

SUPPORTED_EXTENSIONS = (".csv", ".parquet", ".pq")


class DataSourceError(ValueError):
    """A data source cannot be read or lacks a requested column."""


def _check_path(path: str | PathLike[str]) -> tuple[Path, str]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataSourceError(
            f"unsupported data file extension {p.suffix or '(none)'!r} for {p}; "
            f"supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if not p.is_file():
        raise DataSourceError(f"data file not found: {p}")
    return p, ext


def table_columns(path: str | PathLike[str]) -> list[str]:
    """The column names of a CSV or Parquet file, read from its header or schema only."""
    p, ext = _check_path(path)
    try:
        if ext == ".csv":
            return [str(c) for c in pd.read_csv(p, nrows=0).columns]
        import pyarrow.parquet as pq

        schema = pq.read_schema(p)
        meta = schema.pandas_metadata or {}
        index = {c for c in meta.get("index_columns", []) if isinstance(c, str)}
        return [n for n in schema.names if n not in index]
    except Exception as exc:  # pragma: no cover - reader specific failures
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc


def load_table(path: str | PathLike[str], columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet file into a DataFrame, choosing the reader by file extension.

    With ``columns``, only those columns are read (in that order), which takes a fraction of
    the time and memory of the whole table when it is wide. A name that is not in the file
    raises :class:`DataSourceError` listing the columns it has.
    """
    p, ext = _check_path(path)
    if columns is not None:
        columns = list(dict.fromkeys(columns))
        available = table_columns(p)
        missing = [c for c in columns if c not in available]
        if missing:
            raise DataSourceError(
                f"column {missing[0]!r} not found in {p}; available columns: {', '.join(available)}"
            )
    try:
        if ext == ".csv":
            if columns is None:
                return pd.read_csv(p)
            return pd.read_csv(p, usecols=columns)[columns]
        if columns is None:
            return pd.read_parquet(p)
        return pd.read_parquet(p, columns=columns)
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
    return table_column(load_table(path, [column]), column, path)
