import numpy as np
import pandas as pd
import pytest

from kerteriz.data import DataSourceError, load_column, load_table, table_column

FRAME = pd.DataFrame({"name": ["a", "b", "c"], "x": [1.0, 2.5, 4.0], "n": [1, 2, 3]})


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "table.csv"
    FRAME.to_csv(path, index=False)
    return path


@pytest.fixture
def parquet_path(tmp_path):
    path = tmp_path / "table.parquet"
    FRAME.to_parquet(path, index=False)
    return path


def test_load_csv(csv_path):
    table = load_table(csv_path)
    assert list(table.columns) == ["name", "x", "n"]
    np.testing.assert_array_equal(table["x"], FRAME["x"])


def test_load_parquet(parquet_path):
    table = load_table(parquet_path)
    pd.testing.assert_frame_equal(table, FRAME)


def test_load_accepts_str_and_upper_case_extension(tmp_path):
    path = tmp_path / "TABLE.CSV"
    FRAME.to_csv(path, index=False)
    assert len(load_table(str(path))) == 3


@pytest.mark.parametrize("fixture", ["csv_path", "parquet_path"])
def test_load_column(fixture, request):
    path = request.getfixturevalue(fixture)
    x = load_column(path, "x")
    assert x.dtype == np.float64
    np.testing.assert_array_equal(x, [1.0, 2.5, 4.0])
    np.testing.assert_array_equal(load_column(path, "n"), [1.0, 2.0, 3.0])


def test_unknown_extension(tmp_path):
    path = tmp_path / "table.xlsx"
    path.write_text("x")
    with pytest.raises(DataSourceError, match=r"unsupported data file extension '\.xlsx'"):
        load_table(path)
    with pytest.raises(DataSourceError, match="table.xlsx"):
        load_table(path)


def test_no_extension(tmp_path):
    with pytest.raises(DataSourceError, match="none"):
        load_table(tmp_path / "table")


def test_missing_file(tmp_path):
    path = tmp_path / "missing.csv"
    with pytest.raises(DataSourceError, match="data file not found") as info:
        load_table(path)
    assert "missing.csv" in str(info.value)


def test_missing_column(csv_path):
    with pytest.raises(DataSourceError) as info:
        load_column(csv_path, "y")
    msg = str(info.value)
    assert "'y'" in msg
    assert "table.csv" in msg
    assert "name, x, n" in msg


def test_non_numeric_column(csv_path):
    with pytest.raises(DataSourceError, match="'name'.*not numeric"):
        load_column(csv_path, "name")


def test_table_column_uses_path_in_errors():
    with pytest.raises(DataSourceError, match="somewhere.csv"):
        table_column(FRAME, "zzz", "somewhere.csv")


def test_data_source_error_is_value_error():
    assert issubclass(DataSourceError, ValueError)
