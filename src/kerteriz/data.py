"""Tabular data sources: CSV and Parquet files read into pandas DataFrames, and a look at a
file without reading all of it (:func:`inspect_table`)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "COLUMN_TYPES",
    "SUPPORTED_EXTENSIONS",
    "DataSourceError",
    "TableInspection",
    "inspect_table",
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


# ---------------------------------------------------------------------------
# A look at a file
# ---------------------------------------------------------------------------

NUMBER, WHOLE, TEXT, DATE, BOOLEAN = "number", "whole number", "text", "date", "true or false"
COLUMN_TYPES = (NUMBER, WHOLE, TEXT, DATE, BOOLEAN)
"""The plain type names :func:`inspect_table` gives a column."""

DEFAULT_HEAD = 20
CHUNK_ROWS = 100_000  # rows of a CSV read at a time
DATE_PROBE = 20  # values of a text chunk tried as dates before all of them are


@dataclass(frozen=True)
class TableInspection:
    """What :func:`inspect_table` found in a file.

    ``columns`` has one entry per column: its ``name``, its plain ``type`` (one of
    :data:`COLUMN_TYPES`) and its count of ``missing`` values. ``head`` holds the first rows.
    ``seconds`` is the time the inspection took and ``source`` says where the counts came
    from: ``metadata`` (a Parquet file's own statistics) or ``data`` (the rows were read).
    """

    path: Path
    format: str
    bytes: int
    rows: int
    columns: list[dict[str, Any]]
    head: pd.DataFrame
    seconds: float
    source: str

    @property
    def names(self) -> list[str]:
        return [c["name"] for c in self.columns]

    def types(self) -> dict[str, str]:
        return {c["name"]: c["type"] for c in self.columns}


def inspect_table(path: str | PathLike[str], limit: int = DEFAULT_HEAD) -> TableInspection:
    """The columns of a CSV or Parquet file with a plain type each, the row count, the count
    of missing values per column and the first ``limit`` rows.

    A Parquet file is described from its own metadata (schema, row count and the null counts
    of its statistics); only the first rows are read, and the columns whose statistics have no
    null count, one at a time. A CSV file is read in chunks of :data:`CHUNK_ROWS` rows, so
    memory stays bounded whatever its size. A row with more or fewer fields than the header
    raises :class:`DataSourceError` naming its line.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise DataSourceError(f"limit must be a whole number of rows, at least 0, got {limit!r}")
    p, ext = _check_path(path)
    started = time.perf_counter()
    if ext == ".csv":
        rows, columns, head = _inspect_csv(p, limit)
        source = "data"
    else:
        rows, columns, head, source = _inspect_parquet(p, limit)
    if not columns:
        raise DataSourceError(f"data file {p} has no columns")
    return TableInspection(
        path=p,
        format="csv" if ext == ".csv" else "parquet",
        bytes=p.stat().st_size,
        rows=rows,
        columns=columns,
        head=head,
        seconds=time.perf_counter() - started,
        source=source,
    )


def _check_lines(p: Path, names: list[str]) -> int:
    """The number of data rows of a CSV file; raises at the first row whose number of fields
    differs from the header's (pandas fills a short row with missing values instead)."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    bad: list[Any] = []

    def invalid_row(row: Any) -> str:
        bad.append(row)
        return "error"

    first = names[0]
    try:
        reader = pacsv.open_csv(
            p,
            read_options=pacsv.ReadOptions(use_threads=False, block_size=1 << 22),
            parse_options=pacsv.ParseOptions(invalid_row_handler=invalid_row),
            convert_options=pacsv.ConvertOptions(
                include_columns=[first], column_types={first: pa.string()}
            ),
        )
        return sum(batch.num_rows for batch in reader)
    except Exception as exc:
        if bad:
            row = bad[0]
            line = f"line {row.number}" if row.number is not None else "a line"
            text = row.text if len(row.text) <= 80 else row.text[:77] + "..."
            raise DataSourceError(
                f"{p}: {line} has {row.actual_columns} fields, the header has "
                f"{row.expected_columns}: {text}"
            ) from None
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc


def _chunk_kind(series: pd.Series, known: str | None) -> str | None:
    """The kind of one chunk of a CSV column: ``int``, ``float``, ``bool``, ``date``,
    ``text``, or None when the chunk has no values. ``known`` is the kind so far."""
    present = series.dropna()
    if present.empty:
        return None
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        x = present.to_numpy(dtype=float)
        whole = bool(np.all(np.isfinite(x) & (x == np.floor(x))))
        return "int" if whole else "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    inferred = pd.api.types.infer_dtype(present, skipna=True)
    if inferred == "boolean":
        return "bool"
    if inferred != "string" or known == "text":
        return "text"
    for values in (present.iloc[:DATE_PROBE], present):
        parsed = pd.to_datetime(values, format="ISO8601", errors="coerce")
        if parsed.isna().any():
            return "text"
    return "date"


def _plain_type(kinds: set[str]) -> str:
    if not kinds or kinds == {"int"}:
        # a column with no values at all reads as missing numbers, as describe treats it
        return WHOLE if kinds else NUMBER
    if kinds <= {"int", "float"}:
        return NUMBER
    if kinds == {"bool"}:
        return BOOLEAN
    if kinds == {"date"}:
        return DATE
    return TEXT


def _inspect_csv(p: Path, limit: int) -> tuple[int, list[dict[str, Any]], pd.DataFrame]:
    try:
        names = [str(c) for c in pd.read_csv(p, nrows=0).columns]
    except pd.errors.EmptyDataError:
        raise DataSourceError(f"data file {p} has no columns") from None
    except Exception as exc:
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc
    if not names:
        raise DataSourceError(f"data file {p} has no columns")
    rows = _check_lines(p, names)
    kinds: dict[str, set[str]] = {n: set() for n in names}
    missing = dict.fromkeys(names, 0)
    head: pd.DataFrame | None = None
    try:
        with pd.read_csv(p, chunksize=CHUNK_ROWS, low_memory=False) as chunks:
            for chunk in chunks:
                if head is None:
                    head = chunk.head(limit).reset_index(drop=True)
                for name, series in chunk.items():
                    name = str(name)
                    missing[name] += int(series.isna().sum())
                    known = TEXT if "text" in kinds[name] else None
                    kind = _chunk_kind(series, known)
                    if kind is not None:
                        kinds[name].add(kind)
    except DataSourceError:
        raise
    except Exception as exc:
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc
    if head is None:
        head = pd.DataFrame(columns=names)
    columns = [{"name": n, "type": _plain_type(kinds[n]), "missing": missing[n]} for n in names]
    return rows, columns, head


def _arrow_type(kind: Any) -> str:
    import pyarrow as pa

    if pa.types.is_dictionary(kind):
        kind = kind.value_type
    if pa.types.is_boolean(kind):
        return BOOLEAN
    if pa.types.is_integer(kind):
        return WHOLE
    if pa.types.is_floating(kind) or pa.types.is_decimal(kind):
        return NUMBER
    if pa.types.is_timestamp(kind) or pa.types.is_date(kind):
        return DATE
    return TEXT


def _inspect_parquet(p: Path, limit: int) -> tuple[int, list[dict[str, Any]], pd.DataFrame, str]:
    import pyarrow.parquet as pq

    try:
        file = pq.ParquetFile(p)
        schema = file.schema_arrow
        meta = file.metadata
    except Exception as exc:
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc
    index = {
        c for c in (schema.pandas_metadata or {}).get("index_columns", []) if isinstance(c, str)
    }
    fields = [f for f in schema if f.name not in index]
    names = [f.name for f in fields]
    if not names:
        raise DataSourceError(f"data file {p} has no columns")
    nulls: dict[str, int | None] = {}
    for name in names:
        total: int | None = 0
        for g in range(meta.num_row_groups):
            group = meta.row_group(g)
            chunk = next(
                (group.column(c) for c in range(group.num_columns)
                 if group.column(c).path_in_schema == name),
                None,
            )  # fmt: skip
            stats = chunk.statistics if chunk is not None else None
            if stats is None or not stats.has_null_count:
                total = None
                break
            total += int(stats.null_count)
        nulls[name] = total
    source = "metadata"
    try:
        for name in [n for n, v in nulls.items() if v is None]:
            source = "data"
            nulls[name] = sum(b.column(0).null_count for b in file.iter_batches(columns=[name]))
        if limit and meta.num_rows:
            batches = []
            for batch in file.iter_batches(batch_size=limit, columns=names):
                batches.append(batch.to_pandas())
                if sum(len(b) for b in batches) >= limit:
                    break
            head = pd.concat(batches, ignore_index=True).head(limit)
        else:
            head = schema.empty_table().select(names).to_pandas()
    except Exception as exc:
        raise DataSourceError(f"could not read data file {p}: {exc}") from exc
    columns = [
        {"name": f.name, "type": _arrow_type(f.type), "missing": int(nulls[f.name] or 0)}
        for f in fields
    ]
    return int(meta.num_rows), columns, head.reset_index(drop=True), source
