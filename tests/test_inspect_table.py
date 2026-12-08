"""inspect_table, the column chart and describe on a path: the library functions and the
inspect_table and column_chart commands the web app's Data tab uses."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kerteriz import charts, commands, data
from kerteriz.data import DataSourceError, inspect_table

N = 500


@pytest.fixture
def frame():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "cost": rng.normal(100, 15, N),
            "units": rng.integers(0, 50, N),
            "site": rng.choice(["north", "south", "east"], N),
            "day": pd.date_range("2024-01-01", periods=N, freq="D").strftime("%Y-%m-%d"),
            "late": rng.random(N) < 0.25,
        }
    )
    df.loc[::10, "cost"] = np.nan
    df.loc[5, "site"] = None
    return df


@pytest.fixture
def csv_path(tmp_path, frame):
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def parquet_path(tmp_path, frame):
    path = tmp_path / "table.parquet"
    frame.to_parquet(path, index=False)
    return path


def run(name, *args, **kwargs):
    return commands.execute(name, *args, **kwargs)


# -- inspect_table: CSV ----------------------------------------------------------------------


def test_csv_columns_types_rows_and_missing(csv_path, frame):
    found = inspect_table(csv_path)
    assert found.format == "csv"
    assert found.rows == N
    assert found.names == list(frame.columns)
    assert found.types() == {
        "cost": "number",
        "units": "whole number",
        "site": "text",
        "day": "date",
        "late": "true or false",
    }
    assert {c["name"]: c["missing"] for c in found.columns} == {
        "cost": 50,
        "units": 0,
        "site": 1,
        "day": 0,
        "late": 0,
    }
    assert found.source == "data"
    assert found.bytes == csv_path.stat().st_size
    assert found.seconds >= 0


def test_csv_head_has_the_first_rows(csv_path, frame):
    found = inspect_table(csv_path, limit=4)
    assert len(found.head) == 4
    assert list(found.head.columns) == list(frame.columns)
    np.testing.assert_allclose(found.head["units"], frame["units"].head(4))
    assert inspect_table(csv_path).head.shape == (20, 5)
    assert inspect_table(csv_path, limit=0).head.empty


def test_csv_is_read_in_chunks_and_types_combine_across_them(tmp_path, monkeypatch):
    # chunks of 3 rows: the first chunk of `a` is whole, a later one has a fraction; `b` looks
    # like dates until a later chunk; `c` is whole with missing values in a chunk (read as
    # floats there); `d` is true or false with a missing value
    path = tmp_path / "mixed.csv"
    path.write_text(
        "a,b,c,d\n"
        "1,2024-01-01,1,True\n2,2024-01-02,2,False\n3,2024-01-03,3,True\n"
        "4.5,2024-01-04,,False\n5,not a date,5,\n6,2024-01-06,6,True\n"
        "7,2024-01-07,7,False\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "CHUNK_ROWS", 3)
    chunks = []
    original = pd.read_csv

    def spy(*args, **kwargs):
        chunks.append(kwargs.get("chunksize"))
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    found = inspect_table(path)
    assert 3 in chunks
    assert found.rows == 7
    assert found.types() == {"a": "number", "b": "text", "c": "whole number", "d": "true or false"}
    assert [c["missing"] for c in found.columns] == [0, 0, 1, 1]


def test_csv_with_a_header_only(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("a,b\n", encoding="utf-8")
    found = inspect_table(path)
    assert found.rows == 0
    assert found.names == ["a", "b"]
    assert found.head.empty
    # a column with no values reads as missing numbers, as describe treats it
    assert set(found.types().values()) == {"number"}


@pytest.mark.parametrize(
    ("text", "line", "fields"),
    [
        ("a,b,c\n1,2,3\n4,5\n6,7,8\n", 3, 2),
        ("a,b,c\n1,2,3\n4,5,6\n7,8,9,10\n", 4, 4),
    ],
)
def test_csv_rows_of_another_length_name_the_first_bad_line(tmp_path, text, line, fields):
    path = tmp_path / "ragged.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(
        DataSourceError, match=rf"line {line} has {fields} fields, the header has 3"
    ):
        inspect_table(path)


def test_errors(tmp_path):
    with pytest.raises(DataSourceError, match="unsupported data file extension '.txt'"):
        inspect_table(tmp_path / "table.txt")
    with pytest.raises(DataSourceError, match="data file not found"):
        inspect_table(tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(DataSourceError, match="has no columns"):
        inspect_table(empty)
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"\xff\xfe\x00\x81\x82,\x83\n\x00\xff")
    with pytest.raises(DataSourceError, match="could not read data file"):
        inspect_table(binary)
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"this is not a parquet file")
    with pytest.raises(DataSourceError, match="could not read data file"):
        inspect_table(broken)
    with pytest.raises(DataSourceError, match="limit must be"):
        inspect_table(tmp_path / "table.csv", limit=-1)


# -- inspect_table: Parquet ------------------------------------------------------------------


def test_parquet_from_its_metadata(parquet_path, frame, monkeypatch):
    read = []
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: read.append(a) or None)
    found = inspect_table(parquet_path, limit=3)
    assert read == []
    assert found.format == "parquet"
    assert found.source == "metadata"
    assert found.rows == N
    assert found.types() == {
        "cost": "number",
        "units": "whole number",
        "site": "text",
        "day": "text",  # stored as strings: the file says text
        "late": "true or false",
    }
    assert [c["missing"] for c in found.columns] == [50, 0, 1, 0, 0]
    pd.testing.assert_frame_equal(found.head, frame.head(3))


def test_parquet_types_dates_and_index(tmp_path):
    df = pd.DataFrame(
        {
            "when": pd.date_range("2024-01-01", periods=4),
            "code": pd.Categorical(["a", "b", "a", "c"]),
            "price": [1.5, 2.0, None, 4.0],
        },
        index=pd.Index([10, 11, 12, 13], name="id"),
    )
    path = tmp_path / "typed.parquet"
    df.to_parquet(path)
    found = inspect_table(path)
    assert found.types() == {"when": "date", "code": "text", "price": "number"}
    assert [c["missing"] for c in found.columns] == [0, 0, 1]


def test_parquet_without_statistics_counts_missing_from_the_data(tmp_path):
    table = pa.table({"x": [1.0, None, 3.0, None], "y": ["a", "b", None, "d"]})
    path = tmp_path / "plain.parquet"
    pq.write_table(table, path, write_statistics=False, row_group_size=2)
    found = inspect_table(path, limit=3)
    assert found.source == "data"
    assert [c["missing"] for c in found.columns] == [2, 1]
    assert len(found.head) == 3  # across row groups


def test_parquet_without_columns(tmp_path):
    path = tmp_path / "none.parquet"
    pq.write_table(pa.table({}), path)
    with pytest.raises(DataSourceError, match="has no columns"):
        inspect_table(path)


# -- the inspect_table command ---------------------------------------------------------------


def test_inspect_table_command(csv_path, frame):
    document = run("inspect_table", str(csv_path), limit=2)
    assert document["command"] == "inspect_table"
    assert document["rows"] == N
    assert document["format"] == "csv"
    assert [c["type"] for c in document["columns"]][:2] == ["number", "whole number"]
    head = document["head"]
    assert head["columns"] == list(frame.columns)
    assert len(head["rows"]) == 2
    assert head["rows"][1][2] == frame["site"].iloc[1]
    assert isinstance(document["seconds"], float)
    as_json = commands.to_jsonable(document)
    assert as_json["head"]["rows"][0][0] is None  # the missing cost of row 0


def test_inspect_table_command_errors(tmp_path):
    with pytest.raises(commands.CommandError, match="file not found") as missing:
        run("inspect_table", str(tmp_path / "missing.csv"))
    assert missing.value.type == "FileNotFoundError"
    text = tmp_path / "notes.txt"
    text.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(commands.CommandError, match="unsupported data file extension") as wrong:
        run("inspect_table", str(text))
    assert wrong.value.type == "DataSourceError"
    with pytest.raises(commands.CommandError, match="limit must be"):
        run("inspect_table", str(text), limit=-1)


# -- the column chart ------------------------------------------------------------------------


def test_column_chart_of_a_number_is_a_histogram_of_values(frame):
    chart = charts.column_chart(frame["cost"], "cost", bins=10)
    assert chart.kind == "histogram"
    assert int(chart.data["count"].sum()) == frame["cost"].notna().sum()
    assert "450 values, 10 bins" in chart.svg
    assert "Share of values" in chart.svg
    assert "samples" not in chart.svg


def test_column_chart_of_text_and_booleans_is_a_frequency_chart(frame):
    chart = charts.column_chart(frame["site"], "site")
    assert chart.kind == "frequency"
    counts = frame["site"].value_counts()
    assert list(chart.data["value"]) == list(counts.index)
    assert list(chart.data["count"]) == list(counts.to_numpy())
    assert chart.data.attrs == {"n": N - 1, "distinct": 3}
    assert charts.column_chart(frame["late"], "late").kind == "frequency"


def test_frequency_chart_shows_the_top_values_and_breaks_ties_in_order():
    values = ["b", "a", "c", "a", "b", "d", "e"]
    chart = charts.frequency_chart(values, "letter", top=3)
    assert list(chart.data["value"]) == ["a", "b", "c"]
    assert "7 values, 5 distinct; the 3 most frequent shown" in chart.svg
    with pytest.raises(ValueError, match="no values"):
        charts.frequency_chart([None, None], "empty")
    with pytest.raises(ValueError, match="top must be"):
        charts.frequency_chart(values, "letter", top=0)


def test_the_histogram_of_samples_is_unchanged():
    chart = charts.histogram_chart(np.arange(100.0), "x", bins=5)
    assert "100 samples, 5 bins" in chart.svg
    assert "Share of samples" in chart.svg


def test_column_chart_command_reads_only_its_column(csv_path, monkeypatch):
    read = []
    original = data.load_table

    def spy(path, columns=None):
        read.append(columns)
        return original(path, columns)

    monkeypatch.setattr(data, "load_table", spy)
    document = run("column_chart", str(csv_path), column="units")
    assert read == [["units"]]
    assert document["kind"] == "histogram"
    assert document["svg"].startswith("<svg")
    assert document["bytes"] == len(document["svg"].encode("utf-8"))
    assert run("column_chart", str(csv_path), column="site", top=2)["kind"] == "frequency"


def test_column_chart_command_errors(tmp_path, csv_path):
    empty = tmp_path / "gaps.csv"
    empty.write_text("a,b\n,1\n,2\n", encoding="utf-8")
    with pytest.raises(commands.CommandError, match="column 'a' has no values to chart") as none:
        run("column_chart", str(empty), column="a")
    assert none.value.type == "NoValues"
    with pytest.raises(commands.CommandError, match="unknown column") as unknown:
        run("column_chart", str(csv_path), column="nope")
    assert unknown.value.type == "UnknownColumn"
    with pytest.raises(commands.CommandError, match="bins must be"):
        run("column_chart", str(csv_path), column="cost", bins=0)


# -- describe on a path ----------------------------------------------------------------------


def test_describe_reads_only_the_columns_asked_for(csv_path, frame, monkeypatch):
    read = []
    original = data.load_table

    def spy(path, columns=None):
        read.append(columns)
        return original(path, columns)

    monkeypatch.setattr(data, "load_table", spy)
    document = run("describe", str(csv_path), columns=["cost", "site"])
    assert read == [["cost", "site"]]
    numeric = document["numeric"].loc["cost"]
    assert numeric["mean"] == pytest.approx(frame["cost"].mean(), rel=1e-12)
    assert numeric["missing"] == 50
    assert list(document["numeric"].index) == ["cost"]
    site = document["categorical"].loc["site"]
    assert (site["count"], site["missing"], site["distinct"]) == (N - 1, 1, 3)


def test_the_data_commands_are_not_on_the_command_line():
    from kerteriz import cli

    help_text = cli.build_parser().format_help()
    for name in ("inspect_table", "inspect-table", "column_chart", "column-chart"):
        assert name not in help_text
