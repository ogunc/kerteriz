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


# -- reading only the columns an analysis needs ---------------------------------------------

WIDE = pd.DataFrame(
    {f"c{i}": np.arange(50, dtype=float) * (i + 1) for i in range(30)}
    | {"label": [f"g{i % 3}" for i in range(50)]}
)


@pytest.fixture(params=["csv", "parquet"])
def wide_path(request, tmp_path):
    path = tmp_path / f"wide.{request.param}"
    if request.param == "csv":
        WIDE.to_csv(path, index=False)
    else:
        WIDE.to_parquet(path, index=False)
    return path


@pytest.fixture
def reads(monkeypatch):
    """Every data read (CSV body or Parquet file) as the columns it asked for, ``None`` for
    all; reading a CSV header alone (``nrows=0``) is not counted."""
    calls: list[list[str] | None] = []
    read_csv, read_parquet = pd.read_csv, pd.read_parquet

    def csv_spy(*args, **kwargs):
        if kwargs.get("nrows") != 0:
            usecols = kwargs.get("usecols")
            calls.append(None if usecols is None else list(usecols))
        return read_csv(*args, **kwargs)

    def parquet_spy(*args, **kwargs):
        columns = kwargs.get("columns")
        calls.append(None if columns is None else list(columns))
        return read_parquet(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", csv_spy)
    monkeypatch.setattr(pd, "read_parquet", parquet_spy)
    return calls


def test_load_table_reads_only_the_named_columns(wide_path, reads):
    table = load_table(wide_path, ["c7", "label", "c2"])
    assert reads == [["c7", "label", "c2"]]
    assert list(table.columns) == ["c7", "label", "c2"]
    pd.testing.assert_frame_equal(table, WIDE[["c7", "label", "c2"]])


def test_selected_columns_take_a_fraction_of_the_memory(wide_path):
    one = load_table(wide_path, ["c3"])
    whole = load_table(wide_path)
    assert one.memory_usage(deep=True).sum() * 10 < whole.memory_usage(deep=True).sum()


def test_table_columns_reads_the_header(wide_path, reads):
    from kerteriz.data import table_columns

    assert table_columns(wide_path) == list(WIDE.columns)
    assert reads == []


def test_load_table_unknown_column_message(wide_path, reads):
    available = ", ".join(WIDE.columns)
    with pytest.raises(DataSourceError, match=f"column 'nope' not found in .*{available}$"):
        load_table(wide_path, ["c1", "nope"])
    assert reads == []
    with pytest.raises(DataSourceError, match=f"column 'nope' not found in .*{available}$"):
        load_column(wide_path, "nope")


def test_load_column_reads_one_column(wide_path, reads):
    np.testing.assert_array_equal(load_column(wide_path, "c4"), WIDE["c4"])
    assert reads == [["c4"]]


def test_model_reads_each_file_once_with_the_columns_its_inputs_use(wide_path, reads):
    from kerteriz import Model

    model = Model.from_dict(
        {
            "name": "wide",
            "data": {"history": {"path": str(wide_path)}},
            "inputs": {
                "a": {"type": "empirical", "data": "history", "column": "c5"},
                "b": {"type": "fit", "data": "history", "column": "c9", "candidates": ["normal"]},
                "c": {"type": "empirical", "data": "history", "column": "c5"},
            },
            "outputs": {"total": "a + b + c"},
        }
    )
    assert reads == [["c5", "c9"]]
    assert set(model.distributions()) == {"a", "b", "c"}


def test_model_unknown_column_keeps_its_message(wide_path):
    from kerteriz import Model, ModelError

    spec = {
        "name": "wide",
        "data": {"history": {"path": str(wide_path)}},
        "inputs": {
            "a": {"type": "empirical", "data": "history", "column": "c5"},
            "b": {"type": "empirical", "data": "history", "column": "nope"},
        },
        "outputs": {"total": "a + b"},
    }
    available = ", ".join(WIDE.columns)
    with pytest.raises(ModelError, match=f"input 'b': column 'nope' not found .*{available}$"):
        Model.from_dict(spec)


@pytest.mark.parametrize(
    ("call", "columns"),
    [
        ("describe", ["c1", "c2"]),
        ("normality", ["c3"]),
        ("compare_means", ["c3", "label"]),
        ("compare_distributions", ["c3", "label"]),
        ("forecast", ["c6"]),
        ("regress", ["c1", "c2", "c3"]),
        ("train", ["c1", "c2", "c3"]),
    ],
)
def test_analyses_of_a_file_read_only_their_columns(wide_path, reads, call, columns):
    import kerteriz

    if call == "regress":
        pytest.importorskip("statsmodels")
        kerteriz.regress(wide_path, "c1", ["c2", "c3"])
    elif call == "train":
        pytest.importorskip("sklearn")
        table = WIDE.assign(c1=np.random.default_rng(1).normal(size=50))
        if wide_path.suffix == ".csv":
            table.to_csv(wide_path, index=False)
        else:
            table.to_parquet(wide_path, index=False)
        reads.clear()
        kerteriz.train(wide_path, "c1", ["c2", "c3"], seed=1, folds=2)
    elif call == "describe":
        kerteriz.describe(wide_path, ["c1", "c2"])
    elif call == "normality":
        kerteriz.normality(wide_path, "c3")
    elif call == "compare_means":
        kerteriz.compare_means(wide_path, "c3", "label")
    elif call == "compare_distributions":
        kerteriz.compare_distributions(wide_path, "c3", "label")
    else:
        pytest.importorskip("statsmodels")
        kerteriz.forecast(wide_path, "c6", horizon=2, method="naive")
    assert reads == [columns]


def test_analysis_unknown_column_keeps_its_message(wide_path):
    import kerteriz

    available = ", ".join(WIDE.columns)
    with pytest.raises(kerteriz.StatisticsError, match=f"'nope'; available columns: {available}$"):
        kerteriz.describe(wide_path, ["c1", "nope"])


def test_fit_command_reads_one_column(wide_path, reads):
    from kerteriz import commands

    doc = commands.fit(str(wide_path), column="c2", candidates=["normal"])
    assert reads == [["c2"]]
    assert "subsample" not in doc
