"""Tabular prediction: learn one column of a table from the others.

:func:`train` predicts a target column from the other columns with one call. Several
methods compete under cross validation on the training rows, the best is fitted again to all
of them, and a test set held out at the start is used once, for the final report. The result
is a :class:`Predictor`.

Every method shares one preparation pipeline, fitted on training rows only, so nothing leaks
from the test rows into the fit: numeric columns are imputed with the median and scaled,
other columns are imputed with the most frequent value and one hot encoded, and categories
not seen in training are ignored at prediction time.

This module needs scikit-learn, an optional dependency: ``pip install kerteriz[predict]``.
"""

from __future__ import annotations

import secrets
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from kerteriz.datastats import StatisticsError, TableLike, as_table, check_columns, is_numeric

__all__ = ["METHODS", "Predictor", "train"]

INSTALL_HINT = "pip install kerteriz[predict]"
KINDS = ("regression", "classification")
METHODS = ("baseline", "linear", "forest", "boosting", "neural")
MIN_ROWS = 40
DISTINCT_FOR_REGRESSION = 10
CALIBRATION_SHARE = 0.25


def _sklearn() -> Any:
    """The ``sklearn`` package, or ImportError with the install hint."""
    try:
        import sklearn
    except ImportError as exc:
        raise ImportError(
            f"prediction needs scikit-learn, an optional dependency; install it with {INSTALL_HINT}"
        ) from exc
    return sklearn


# ---------------------------------------------------------------------------
# Methods and preparation
# ---------------------------------------------------------------------------


def _estimator(method: str, kind: str, seed: int) -> Any:
    """The scikit-learn estimator of ``method`` with its fixed settings."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.preprocessing import StandardScaler

    regression = kind == "regression"
    if method == "baseline":
        return DummyRegressor(strategy="mean") if regression else DummyClassifier(strategy="prior")
    if method == "linear":
        return Ridge(alpha=1.0) if regression else LogisticRegression(C=1.0, max_iter=1000)
    if method == "forest":
        cls = RandomForestRegressor if regression else RandomForestClassifier
        return cls(n_estimators=100, min_samples_leaf=3, random_state=seed, n_jobs=1)
    if method == "boosting":
        cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
        return cls(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
    settings = {
        "hidden_layer_sizes": (32,),
        "alpha": 1.0,
        "solver": "lbfgs",
        "max_iter": 2000,
        "random_state": seed,
    }
    if regression:
        return TransformedTargetRegressor(
            regressor=MLPRegressor(**settings), transformer=StandardScaler()
        )
    return MLPClassifier(**settings)


def _pipeline(method: str, kind: str, numeric: list[str], categorical: list[str], seed: int):
    """Preparation and estimator in one pipeline, so every fit prepares from its own rows."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    parts = []
    if numeric:
        parts.append(
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            )
        )
    if categorical:
        parts.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    prepare = ColumnTransformer(parts, remainder="drop")
    return Pipeline([("prepare", prepare), ("model", _estimator(method, kind, seed))])


def _features_frame(
    table: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]
) -> pd.DataFrame:
    """The feature columns in a fixed form: numeric as floats, the others as text or NaN."""
    check_columns(table, [*numeric, *categorical])
    out: dict[str, Any] = {}
    for column in numeric:
        try:
            out[column] = pd.to_numeric(table[column], errors="raise").astype(float)
        except (TypeError, ValueError):
            raise StatisticsError(
                f"column {column!r} was numeric in training but holds non numeric values"
            ) from None
    for column in categorical:
        values = table[column].astype(object)
        present = values.notna()
        values = values.where(~present, values.map(str))
        out[column] = values.where(present, np.nan).astype(object)
    return pd.DataFrame(out, index=table.index)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _probabilities(model: Any, x: pd.DataFrame, classes: np.ndarray) -> np.ndarray:
    """Class probabilities in the order of ``classes``, zero for a class the fit never saw."""
    raw = model.predict_proba(x)
    out = np.zeros((len(x), len(classes)))
    position = {c: i for i, c in enumerate(classes)}
    for j, c in enumerate(model.classes_):
        out[:, position[c]] = raw[:, j]
    return out


def _score(model: Any, kind: str, x: pd.DataFrame, y: np.ndarray, classes: Any) -> float:
    """Root mean squared error (regression) or log loss (classification); lower is better."""
    from sklearn.metrics import log_loss

    if kind == "regression":
        return float(np.sqrt(np.mean((y - model.predict(x)) ** 2)))
    return float(log_loss(y, _probabilities(model, x, classes), labels=classes))


def _fit(model: Any, x: pd.DataFrame, y: np.ndarray, notes: set[str]) -> Any:
    """Fit ``model``, collecting the first line of any warning into ``notes``."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model.fit(x, y)
    for w in record:
        notes.add(str(w.message).splitlines()[0])
    return model


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Predictor:
    """A trained predictor; see :func:`train`.

    Attributes
    ----------
    target, kind:
        The predicted column and ``"regression"`` or ``"classification"``.
    features:
        The columns used, in the order given; ``numeric`` and ``categorical`` split them by
        how they are prepared.
    dropped:
        Columns left out, column name to reason (``"constant"`` or ``"identifier"``).
    classes:
        Classification: the classes in sort order; empty for regression.
    chosen:
        The method used for predictions.
    comparison:
        One row per method, best first: ``cv_mean`` and ``cv_std`` of the cross validation
        score (``metric``: ``"rmse"`` or ``"log_loss"``, lower is better), ``fit_seconds``
        (mean per fold), ``chosen`` and ``note`` (warnings raised while fitting).
    rows:
        Row labels of the table by role: ``"training"`` (every row not in the test set),
        ``"test"``, ``"calibration"`` (regression: the training rows held out for the
        intervals) and ``"missing_target"`` (set aside, never used).
    seed:
        The seed of the split, the folds and the estimators; drawn and recorded if not given.
    """

    target: str
    kind: str
    features: tuple[str, ...]
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    dropped: dict[str, str]
    classes: tuple[Any, ...]
    chosen: str
    metric: str
    comparison: pd.DataFrame
    rows: dict[str, pd.Index]
    folds: int
    test_share: float
    seed: int
    _model: Any = field(repr=False, compare=False)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _choose_kind(kind: str, target: pd.Series, name: str) -> str:
    if kind not in ("auto", *KINDS):
        raise StatisticsError(
            f"unknown kind {kind!r}; expected 'auto', 'regression' or 'classification'"
        )
    if kind == "auto":
        many = target.nunique() > DISTINCT_FOR_REGRESSION
        return "regression" if is_numeric(target) and many else "classification"
    if kind == "regression" and not is_numeric(target):
        raise StatisticsError(
            f"regression needs a numeric target; {name!r} has dtype {target.dtype}"
        )
    return kind


def _select_features(
    df: pd.DataFrame, target: str, features: Sequence[str] | str | None
) -> tuple[list[str], list[str], list[str], dict[str, str]]:
    if features is None:
        candidates = [c for c in df.columns if c != target]
    else:
        candidates = [features] if isinstance(features, str) else list(features)
        if len(set(candidates)) != len(candidates):
            raise StatisticsError(f"features lists a column more than once: {candidates}")
        if target in candidates:
            raise StatisticsError(f"column {target!r} cannot be both the target and a feature")
        check_columns(df, candidates)
    dropped: dict[str, str] = {}
    numeric: list[str] = []
    categorical: list[str] = []
    for column in candidates:
        values = df[column].dropna()
        if values.nunique() <= 1:
            dropped[str(column)] = "constant"
        elif not is_numeric(df[column]) and values.nunique() == len(df):
            dropped[str(column)] = "identifier"
        elif is_numeric(df[column]):
            numeric.append(column)
        else:
            categorical.append(column)
    kept = [c for c in candidates if c in numeric or c in categorical]
    if not kept:
        reasons = ", ".join(f"{c} ({r})" for c, r in dropped.items()) or "none given"
        raise StatisticsError(f"no usable feature; columns dropped: {reasons}")
    return kept, numeric, categorical, dropped


def train(
    table: TableLike,
    target: str,
    features: Sequence[str] | str | None = None,
    kind: str = "auto",
    method: str = "auto",
    test_share: float = 0.2,
    folds: int = 5,
    seed: int | None = None,
) -> Predictor:
    """Learn to predict column ``target`` from the ``features`` of ``table``.

    ``table`` is a DataFrame or a path to a CSV or Parquet file. ``features`` defaults to
    every other column; constant columns and identifiers (text whose values are all
    distinct) are dropped and reported. ``kind="auto"`` gives a regression for a numeric
    target with more than 10 distinct values and a classification otherwise. Rows with a
    missing target are set aside and counted.

    A share ``test_share`` of the rows is held out as the test set (stratified by class for
    a classification). Every method in :data:`METHODS` is scored on the rest by ``folds``
    fold cross validation, root mean squared error for a regression and log loss for a
    classification; ``method="auto"`` picks the lowest mean, a named method is used as given
    with the comparison still made. The chosen method is then fitted to all non test rows;
    the test set is used once, for the final report. Without ``seed`` one is drawn and
    recorded in ``predictor.seed``; the same seed gives the same predictor.
    """
    _sklearn()
    from sklearn.base import clone
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

    if method not in ("auto", *METHODS):
        raise StatisticsError(f"unknown method {method!r}; expected 'auto' or one of {METHODS}")
    if not 0 < test_share < 1:
        raise StatisticsError(f"test_share must be between 0 and 1, got {test_share!r}")
    if isinstance(folds, bool) or not isinstance(folds, int | np.integer) or folds < 2:
        raise StatisticsError(f"folds must be an integer of at least 2, got {folds!r}")
    if seed is None:
        seed = secrets.randbits(31)
    elif isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise StatisticsError(f"seed must be a non-negative integer or None, got {seed!r}")
    seed = int(seed)

    df = as_table(table)
    if target not in df.columns:
        available = ", ".join(map(str, df.columns))
        raise StatisticsError(f"target {target!r} is not in the table; columns: {available}")
    missing_target = df.index[df[target].isna()]
    df = df[df[target].notna()]
    if len(df) < MIN_ROWS:
        raise StatisticsError(
            f"{len(df)} rows have a target value; prediction needs at least {MIN_ROWS}"
        )
    kind = _choose_kind(kind, df[target], target)
    kept, numeric, categorical, dropped = _select_features(df, target, features)

    y_all = df[target].to_numpy()
    classes: tuple[Any, ...] = ()
    if kind == "regression":
        y_all = y_all.astype(float)
    else:
        counts = df[target].value_counts()
        if len(counts) < 2:
            raise StatisticsError(f"classification needs at least 2 classes; {target!r} has 1")
        small = counts[counts < folds]
        if len(small):
            listed = ", ".join(f"{c!r} ({n} rows)" for c, n in small.items())
            raise StatisticsError(
                f"every class needs at least folds = {folds} rows; too few: {listed}"
            )
        classes = tuple(np.unique(y_all))
    x_all = _features_frame(df, numeric, categorical)[kept]

    position = np.arange(len(df))
    train_pos, test_pos = train_test_split(
        position,
        test_size=test_share,
        random_state=seed,
        stratify=y_all if kind == "classification" else None,
    )
    train_pos, test_pos = np.sort(train_pos), np.sort(test_pos)
    x_train, y_train = x_all.iloc[train_pos], y_all[train_pos]

    if kind == "regression":
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    class_array = np.array(classes) if classes else None
    records = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. a class with fewer members than folds
        splits = list(splitter.split(x_train, y_train))
    for name in METHODS:
        notes: set[str] = set()
        scores, seconds = [], []
        for fit_idx, score_idx in splits:
            model = _pipeline(name, kind, numeric, categorical, seed)
            start = time.perf_counter()
            _fit(model, x_train.iloc[fit_idx], y_train[fit_idx], notes)
            seconds.append(time.perf_counter() - start)
            scores.append(
                _score(model, kind, x_train.iloc[score_idx], y_train[score_idx], class_array)
            )
        records.append(
            {
                "method": name,
                "cv_mean": float(np.mean(scores)),
                "cv_std": float(np.std(scores, ddof=1)),
                "fit_seconds": float(np.mean(seconds)),
                "note": "; ".join(sorted(notes)),
            }
        )
    comparison = pd.DataFrame(records).set_index("method")
    comparison = comparison.sort_values("cv_mean", kind="stable")
    chosen = str(comparison.index[0]) if method == "auto" else method
    comparison.insert(3, "chosen", comparison.index == chosen)

    final = _fit(
        clone(_pipeline(chosen, kind, numeric, categorical, seed)), x_train, y_train, set()
    )
    rows = {
        "training": df.index[train_pos],
        "test": df.index[test_pos],
        "calibration": df.index[[]],
        "missing_target": missing_target,
    }
    return Predictor(
        target=target,
        kind=kind,
        features=tuple(kept),
        numeric=tuple(numeric),
        categorical=tuple(categorical),
        dropped=dropped,
        classes=classes,
        chosen=chosen,
        metric="rmse" if kind == "regression" else "log_loss",
        comparison=comparison,
        rows=rows,
        folds=int(folds),
        test_share=float(test_share),
        seed=seed,
        _model=final,
    )
