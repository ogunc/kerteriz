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

import json
import math
import os
import secrets
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from kerteriz.datastats import (
    StatisticsError,
    TableLike,
    as_table,
    check_columns,
    fmt,
    is_numeric,
)
from kerteriz.distributions import Bernoulli, Distribution, Empirical

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = [
    "CALIBRATION_ROWS",
    "COMPARE_ROWS",
    "ENCODED_LEVELS",
    "IMPORTANCE_ROWS",
    "MAX_LEVELS",
    "METHODS",
    "NEURAL_MAX_ITER",
    "TRAIN_ROWS",
    "Predictor",
    "train",
]

INSTALL_HINT = "pip install kerteriz[predict]"
KINDS = ("regression", "classification")
METHODS = ("baseline", "linear", "forest", "boosting", "neural")
MIN_ROWS = 40
DISTINCT_FOR_REGRESSION = 10
CALIBRATION_SHARE = 0.25
WEAK_MARGIN = 0.05
# Default feature selection drops text columns with more distinct values than this.
MAX_LEVELS = 50
# One hot encoding keeps at most this many columns per feature; rarer levels share one.
ENCODED_LEVELS = 20
# Above this many rows with a target, a random sample of this size is used.
TRAIN_ROWS = 200_000
# The bounds below apply when more training rows than COMPARE_ROWS are available; measured on
# one machine (4 cores) with a 125000 row table of 10 feature columns.
# The methods are compared on a random sample of this many training rows: cross validation on
# 100000 rows took 276 s for the forest and 202 s for the neural network, on 8000 rows per
# fold 3.9 s and 4.3 s.
COMPARE_ROWS = 10_000
# Most iterations of the neural network's solver on large samples: at 8000 rows it took 994
# iterations (4.3 s); 200 took 0.9 s with no worse test error.
NEURAL_MAX_ITER = 200
# Most training rows held out for the conformal intervals: their residuals only set a
# quantile, and 10000 resolve it to 0.01 %.
CALIBRATION_ROWS = 10_000
# Most test rows the permutation importance shuffles: with the forest it predicts the test set
# 91 times, about 45 s on 25000 rows.
IMPORTANCE_ROWS = 5_000
# Fits of the forest use every core unless the runtime has no threads (Pyodide). On large
# samples the linear algebra library runs on one thread: its threads made the neural network
# 4.7 times slower (20.3 s against 4.3 s on 8000 rows).
BROWSER = sys.platform == "emscripten"
MODEL_FILE = "predictor.joblib"
INFO_FILE = "info.json"
METRIC_NAMES = {"rmse": "root mean squared error", "log_loss": "log loss"}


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


def _threads() -> int:
    """Cores the forest may use: all of them, or one where threads are unavailable."""
    return 1 if BROWSER else max(1, os.cpu_count() or 1)


def _estimator(method: str, kind: str, seed: int, max_iter: int = 2000) -> Any:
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
        "max_iter": max_iter,
        "random_state": seed,
    }
    if regression:
        return TransformedTargetRegressor(
            regressor=MLPRegressor(**settings), transformer=StandardScaler()
        )
    return MLPClassifier(**settings)


def _pipeline(
    method: str,
    kind: str,
    numeric: list[str],
    categorical: list[str],
    seed: int,
    max_iter: int = 2000,
):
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
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                max_categories=ENCODED_LEVELS,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    prepare = ColumnTransformer(parts, remainder="drop")
    return Pipeline([("prepare", prepare), ("model", _estimator(method, kind, seed, max_iter))])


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
    """Fit ``model``, collecting the first line of any warning into ``notes``.

    A forest builds its trees on every core (:func:`_threads`) and predicts on one, which
    gives the same trees and the same sums as one core throughout."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    estimator = model.named_steps["model"]
    forest = isinstance(estimator, RandomForestClassifier | RandomForestRegressor)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        if forest:
            estimator.set_params(n_jobs=_threads())
        try:
            model.fit(x, y)
        finally:
            if forest:
                estimator.set_params(n_jobs=1)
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
        Columns left out, column name to reason: ``"constant"``, ``"identifier"``, and with
        the default feature selection ``"date stored as text"`` or ``"<n> levels, more than
        50"`` (:data:`MAX_LEVELS`).
    classes:
        Classification: the classes in sort order; empty for regression.
    chosen:
        The method used for predictions.
    comparison:
        One row per method, best first: ``cv_mean`` and ``cv_std`` of the cross validation
        score (``metric``: ``"rmse"`` or ``"log_loss"``, lower is better), ``fit_seconds``
        (mean per fold), ``chosen`` and ``note`` (warnings raised while fitting).
    test:
        The final report on the test set. Regression: ``n``, ``mae``, ``rmse``,
        ``r_squared`` and the same three for the baseline (``baseline_mae`` and so on).
        Classification: ``n``, ``accuracy``, ``balanced_accuracy``, ``log_loss``, ``auc``
        (two classes only), ``confusion`` (a DataFrame, actual classes as rows, predicted as
        columns), ``baseline_accuracy`` and ``baseline_log_loss``.
    rows:
        Row labels of the table by role: ``"training"`` (every row not in the test set),
        ``"test"``, ``"calibration"`` (regression: the training rows held out for the
        intervals) and ``"missing_target"`` (set aside, never used).
    seed:
        The seed of the split, the folds and the estimators; drawn and recorded if not given.
    row_counts:
        The rows each step used: ``comparison`` (training rows of the cross validation),
        ``final`` (training rows of the final fit), ``calibration`` (regression: rows whose
        residuals set the intervals), ``test`` and ``importance`` (test rows the permutation
        importance shuffles). Above :data:`COMPARE_ROWS` training rows the comparison,
        calibration and importance use bounded random samples and the neural network at most
        :data:`NEURAL_MAX_ITER` iterations.
    subsample:
        ``None`` when every row with a target was used; otherwise ``{"rows": ..., "of": ...,
        "seed": ...}``, the size of the random sample (stratified by class for a
        classification) that training, calibration and test were drawn from, out of how many
        rows with a target.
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
    test: dict[str, Any]
    rows: dict[str, pd.Index]
    folds: int
    test_share: float
    seed: int
    _model: Any = field(repr=False, compare=False)
    _residuals: np.ndarray = field(repr=False, compare=False)
    _test_x: pd.DataFrame = field(repr=False, compare=False)
    _test_y: np.ndarray = field(repr=False, compare=False)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    subsample: dict[str, Any] | None = None
    row_counts: dict[str, int] | None = None

    @property
    def positive(self) -> Any:
        """Two classes: the class whose probability :meth:`distribution` models (the second
        in sort order); otherwise ``None``."""
        return self.classes[1] if len(self.classes) == 2 else None

    # -- prediction -------------------------------------------------------------------

    def _rows(self, rows: Any) -> pd.DataFrame:
        if isinstance(rows, pd.DataFrame):
            frame = rows
        elif isinstance(rows, pd.Series):
            frame = rows.to_frame().T
        elif isinstance(rows, Mapping):
            frame = pd.DataFrame([dict(rows)])
        else:
            frame = pd.DataFrame(list(rows))
        if not len(frame):
            raise StatisticsError("no rows to predict")
        return _features_frame(frame, self.numeric, self.categorical)[list(self.features)]

    def _half_width(self, level: float) -> float:
        """Split conformal half width: the ``ceil((n + 1) * level)``-th smallest absolute
        calibration residual, infinite when there are too few residuals for ``level``."""
        if not 0 < level < 1:
            raise StatisticsError(f"level must be between 0 and 1, got {level!r}")
        scores = np.sort(np.abs(self._residuals))
        k = math.ceil((len(scores) + 1) * level)
        if k > len(scores):
            warnings.warn(
                f"{len(scores)} calibration residuals are too few for a {level:.0%} interval; "
                "the interval is unbounded",
                stacklevel=3,
            )
            return math.inf
        return float(scores[k - 1])

    def predict(self, rows: Any, level: float = 0.9) -> pd.DataFrame:
        """Predict ``rows`` (a DataFrame, one dict or a list of dicts); extra columns are
        ignored and missing feature values are filled as in training.

        Regression: columns ``prediction``, ``lower`` and ``upper``, a split conformal
        interval that holds a new value with probability ``level`` on average over new rows
        like the training rows. Classification: ``predicted`` (the most probable class) and
        one column ``probability_<class>`` per class, summing to 1.
        """
        x = self._rows(rows)
        if self.kind == "regression":
            half = self._half_width(level)
            prediction = np.asarray(self._model.predict(x), dtype=float)
            return pd.DataFrame(
                {"prediction": prediction, "lower": prediction - half, "upper": prediction + half},
                index=x.index,
            )
        prob = _probabilities(self._model, x, np.array(self.classes))
        out = pd.DataFrame(
            {"predicted": np.array(self.classes, dtype=object)[prob.argmax(axis=1)]},
            index=x.index,
        )
        for j, c in enumerate(self.classes):
            out[f"probability_{c}"] = prob[:, j]
        return out

    def fill_missing(self, table: TableLike, level: float = 0.9) -> pd.DataFrame:
        """The rows of ``table`` whose target is missing, with the target filled by its
        prediction and the other columns of :meth:`predict` added."""
        df = as_table(table)
        check_columns(df, [self.target])
        missing = df[df[self.target].isna()]
        if not len(missing):
            return missing.copy()
        prediction = self.predict(missing, level)
        out = missing.copy()
        first = "prediction" if self.kind == "regression" else "predicted"
        if self.kind == "classification":
            out[self.target] = out[self.target].astype(object)
        out[self.target] = prediction[first]
        return out.join(prediction.drop(columns=first))

    def distribution(self, row: Any) -> Distribution:
        """The prediction for one row as a kerteriz distribution, for use as a model input.

        Regression: an :class:`Empirical` of the prediction plus each calibration residual,
        so its spread is the error the method made on rows it was not fitted to.
        Classification with two classes: a :class:`Bernoulli` whose ``p`` is the predicted
        probability of :attr:`positive`.
        """
        x = self._rows(row)
        if len(x) != 1:
            raise StatisticsError(f"distribution() takes one row, got {len(x)}")
        if self.kind == "regression":
            prediction = float(np.asarray(self._model.predict(x), dtype=float)[0])
            return Empirical(prediction + self._residuals)
        if len(self.classes) != 2:
            raise StatisticsError(
                f"distribution() needs a regression or two classes; {self.target!r} has "
                f"{len(self.classes)}"
            )
        prob = _probabilities(self._model, x, np.array(self.classes))
        return Bernoulli(float(prob[0, 1]))

    # -- chart ------------------------------------------------------------------------

    def chart(self, kind: str = "importance", title: str | None = None) -> Chart:
        """A :class:`kerteriz.Chart`: ``"importance"`` (default), the permutation importance
        of each feature, or ``"comparison"``, the cross validated score of each method."""
        from kerteriz.charts import predictor_chart

        return predictor_chart(self, kind, title)

    # -- report -----------------------------------------------------------------------

    def importance(self, repeats: int = 10) -> pd.DataFrame:
        """Permutation importance of each feature on the test set.

        Each feature is shuffled ``repeats`` times and the test score (root mean squared
        error, or log loss) recomputed; ``importance`` is the mean increase in error, in the
        units of the score, and ``std`` its spread over the repeats. Sorted largest first. A
        feature near zero adds nothing the others do not already carry.
        """
        key = f"importance_{repeats}"
        if key not in self._cache:
            from sklearn.inspection import permutation_importance

            classes = np.array(self.classes) if self.classes else None

            def scorer(model: Any, x: pd.DataFrame, y: np.ndarray) -> float:
                return -_score(model, self.kind, x, y, classes)

            x, y = self._test_x, self._test_y
            rows = (self.row_counts or {}).get("importance", len(x))
            if rows < len(x):
                pick = np.random.default_rng(self.seed).choice(len(x), size=rows, replace=False)
                pick = np.sort(pick)
                x, y = x.iloc[pick], y[pick]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = permutation_importance(
                    self._model,
                    x,
                    y,
                    scoring=scorer,
                    n_repeats=repeats,
                    random_state=self.seed,
                )
            table = pd.DataFrame(
                {"importance": result.importances_mean, "std": result.importances_std},
                index=pd.Index(self.features, name="feature"),
            )
            self._cache[key] = table.sort_values("importance", ascending=False, kind="stable")
        return self._cache[key].copy()

    def _weak(self) -> bool:
        """True when the chosen method beats the baseline on the test set by less than 5 %."""
        if self.chosen == "baseline":
            return True
        key = "rmse" if self.kind == "regression" else "log_loss"
        return self.test[key] > (1 - WEAK_MARGIN) * self.test[f"baseline_{key}"]

    def text(self) -> str:
        """A short plain summary."""
        t = self.test
        n_train = len(self.rows["training"])
        n_cal = len(self.rows["calibration"])
        held = f" ({n_cal} of them also held out for the intervals)" if n_cal else ""
        lines = [
            f"Prediction of {self.target} ({self.kind}) from {len(self.features)} column(s): "
            f"{', '.join(map(str, self.features))}.",
            f"Rows: {n_train} for training{held}, {len(self.rows['test'])} for the test, "
            f"{len(self.rows['missing_target'])} with a missing target set aside.",
        ]
        if self.subsample is not None:
            lines.append(
                f"Sample: {self.subsample['rows']} of the {self.subsample['of']} rows with a "
                f"target, drawn at random (seed {self.subsample['seed']}), were used."
            )
        counts = self.row_counts
        if counts is not None and (
            counts["comparison"] < n_train
            or counts["importance"] < counts["test"]
            or (n_cal and n_cal < math.ceil(n_train * CALIBRATION_SHARE))
        ):
            calibration = f", calibration {counts['calibration']}" if n_cal else ""
            lines.append(
                f"Rows used: comparison {counts['comparison']}, final fit {counts['final']}"
                f"{calibration}, test {counts['test']}, importance {counts['importance']}."
            )
        if self.dropped:
            listed = ", ".join(f"{c} ({r})" for c, r in self.dropped.items())
            lines.append(f"Columns dropped: {listed}.")
        best = self.comparison.index[0]
        why = (
            f"lowest cross validated {METRIC_NAMES[self.metric]} over {self.folds} folds"
            if self.chosen == best
            else f"named; {best} had the lowest cross validated {METRIC_NAMES[self.metric]}"
        )
        lines.append(f"Method: {self.chosen} ({why}; seed {self.seed}).")
        if self.kind == "regression":
            lines.append(
                f"Test: root mean squared error {fmt(t['rmse'])} (baseline "
                f"{fmt(t['baseline_rmse'])}), mean absolute error {fmt(t['mae'])} (baseline "
                f"{fmt(t['baseline_mae'])}), R squared {t['r_squared']:.3f}."
            )
        else:
            auc = f", area under the curve {t['auc']:.3f}" if "auc" in t else ""
            lines.append(
                f"Test: accuracy {t['accuracy']:.1%} (baseline {t['baseline_accuracy']:.1%}), "
                f"balanced accuracy {t['balanced_accuracy']:.1%}, log loss {t['log_loss']:.3f} "
                f"(baseline {t['baseline_log_loss']:.3f}){auc}."
            )
        importance = self.importance()
        top = importance[importance["importance"] > 0].head(3)
        if len(top):
            lines.append(f"Top drivers: {', '.join(map(str, top.index))}.")
        else:
            lines.append("Top drivers: none; shuffling any single feature does not hurt the test.")
        if self._weak():
            lines.append(
                "Caution: the chosen method barely beats the baseline on the test set; the "
                "features carry little usable signal about the target."
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()

    # -- saving -----------------------------------------------------------------------

    def save(self, folder: str | PathLike[str]) -> Path:
        """Write the predictor to ``folder`` (created if needed): ``predictor.joblib`` and
        ``info.json`` with the versions, target, features, seed and scores. Returns the
        folder."""
        import joblib
        import sklearn

        from kerteriz import __version__

        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / MODEL_FILE)
        scores = {k: v for k, v in self.test.items() if isinstance(v, int | float)}
        info = {
            "kerteriz": __version__,
            "scikit-learn": sklearn.__version__,
            "target": self.target,
            "kind": self.kind,
            "features": list(self.features),
            "chosen": self.chosen,
            "seed": self.seed,
            "cross_validation": {str(m): float(v) for m, v in self.comparison["cv_mean"].items()},
            "test": {k: float(v) for k, v in scores.items()},
        }
        if self.subsample is not None:
            info["subsample"] = dict(self.subsample)
        if self.row_counts is not None:
            info["row_counts"] = dict(self.row_counts)
        (path / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, folder: str | PathLike[str]) -> Predictor:
        """Read a predictor written by :meth:`save`.

        Loading runs code stored in the file: only load folders you trust. Warns when the
        installed scikit-learn version differs from the one that saved it.
        """
        _sklearn()
        import joblib
        import sklearn

        path = Path(folder)
        info = json.loads((path / INFO_FILE).read_text(encoding="utf-8"))
        saved = info.get("scikit-learn")
        if saved != sklearn.__version__:
            warnings.warn(
                f"predictor saved with scikit-learn {saved}, loaded with "
                f"{sklearn.__version__}; predictions may differ or fail",
                stacklevel=2,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # scikit-learn's own version warning
            predictor = joblib.load(path / MODEL_FILE)
        if not isinstance(predictor, cls):
            raise StatisticsError(f"{path / MODEL_FILE} does not hold a kerteriz Predictor")
        return predictor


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


def _looks_like_dates(values: pd.Series) -> bool:
    """True when every distinct value (up to the first 200) is text that parses as a date
    or time and is not a plain number."""
    sample = pd.Series(pd.unique(values.astype(str))[:200], dtype=object)
    if not len(sample) or not sample.str.contains(r"\d").all():
        return False
    if sample.str.fullmatch(r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*").any():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError, OverflowError):
            return False
    return bool(parsed.notna().all())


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
        levels = values.nunique()
        text = not is_numeric(df[column])
        if levels <= 1:
            dropped[str(column)] = "constant"
        elif text and levels == len(df):
            dropped[str(column)] = "identifier"
        elif text and features is None and _looks_like_dates(values):
            dropped[str(column)] = "date stored as text"
        elif text and features is None and levels > MAX_LEVELS:
            dropped[str(column)] = f"{levels} levels, more than {MAX_LEVELS}"
        elif not text:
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
    max_rows: int | None = TRAIN_ROWS,
    bounded: bool = True,
) -> Predictor:
    """Learn to predict column ``target`` from the ``features`` of ``table``.

    ``table`` is a DataFrame or a path to a CSV or Parquet file. ``features`` defaults to
    every other column; constant columns, identifiers (text whose values are all distinct),
    dates stored as text and text columns with more than :data:`MAX_LEVELS` (50) distinct
    values are dropped and reported. Named ``features`` are used even when they are dates or
    have many levels. Text columns are one hot encoded into at most :data:`ENCODED_LEVELS`
    (20) columns each, the rarest levels sharing the last one. ``kind="auto"`` gives a
    regression for a numeric target with more than 10 distinct values and a classification
    otherwise. Rows with a missing target are set aside and counted.

    A share ``test_share`` of the rows is held out as the test set (stratified by class for
    a classification). Every method in :data:`METHODS` is scored on the rest by ``folds``
    fold cross validation, root mean squared error for a regression and log loss for a
    classification; ``method="auto"`` picks the lowest mean, a named method is used as given
    with the comparison still made. The chosen method is then fitted to all non test rows;
    the test set is used once, for the final report. Without ``seed`` one is drawn and
    recorded in ``predictor.seed``; the same seed gives the same predictor.

    With more than ``max_rows`` rows that have a target (default :data:`TRAIN_ROWS`,
    200000), a random sample of ``max_rows`` of them (stratified by class for a
    classification, drawn with ``seed``) is used for everything above, and recorded in
    ``predictor.subsample``. ``max_rows=None`` uses every row.

    With more than :data:`COMPARE_ROWS` (10000) training rows, the methods are compared on
    a random sample of that many of them, the neural network stops after at most
    :data:`NEURAL_MAX_ITER` (200) iterations, at most :data:`CALIBRATION_ROWS` (10000) rows
    are held out for the intervals and the importance shuffles at most
    :data:`IMPORTANCE_ROWS` (5000) test rows; the chosen method is still fitted to every
    training row. ``predictor.row_counts`` and the text say how many rows each step used.
    ``bounded=False`` lifts these bounds.
    """
    _sklearn()
    from sklearn.model_selection import train_test_split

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
    if max_rows is not None and (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int | np.integer)
        or max_rows < MIN_ROWS
    ):
        raise StatisticsError(
            f"max_rows must be an integer of at least {MIN_ROWS} or None, got {max_rows!r}"
        )

    if features is None:
        df = as_table(table)
    else:
        df = as_table(table, [target, *([features] if isinstance(features, str) else features)])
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
    subsample = None
    if max_rows is not None and len(df) > max_rows:
        counts = df[target].value_counts()
        stratify = df[target] if kind == "classification" and counts.min() >= 2 else None
        sample_pos, _ = train_test_split(
            np.arange(len(df)), train_size=int(max_rows), random_state=seed, stratify=stratify
        )
        subsample = {"rows": int(max_rows), "of": len(df), "seed": seed}
        df = df.iloc[np.sort(sample_pos)]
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

    large = bool(bounded) and len(train_pos) > COMPARE_ROWS
    arguments = {
        "kind": kind, "method": method, "folds": int(folds), "test_share": float(test_share),
        "seed": seed, "target": target, "kept": kept, "numeric": numeric,
        "categorical": categorical, "dropped": dropped, "classes": classes, "x_all": x_all,
        "y_all": y_all, "train_pos": train_pos, "test_pos": test_pos,
        "rows": {"training": df.index[train_pos], "test": df.index[test_pos],
                 "missing_target": missing_target, "index": df.index},
        "subsample": subsample, "large": large,
    }  # fmt: skip
    if not large:
        return _train_rows(**arguments)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        return _train_rows(**arguments)


def _train_rows(
    *,
    kind: str,
    method: str,
    folds: int,
    test_share: float,
    seed: int,
    target: str,
    kept: list[str],
    numeric: list[str],
    categorical: list[str],
    dropped: dict[str, str],
    classes: tuple[Any, ...],
    x_all: pd.DataFrame,
    y_all: np.ndarray,
    train_pos: np.ndarray,
    test_pos: np.ndarray,
    rows: dict[str, pd.Index],
    subsample: dict[str, Any] | None,
    large: bool,
) -> Predictor:
    """The comparison, the final fit, the calibration and the test report of :func:`train`;
    ``large`` applies the bounds for large samples."""
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

    max_iter = NEURAL_MAX_ITER if large else 2000
    x_train, y_train = x_all.iloc[train_pos], y_all[train_pos]
    x_compare, y_compare = x_train, y_train
    if large:
        pick, _ = train_test_split(
            np.arange(len(train_pos)),
            train_size=COMPARE_ROWS,
            random_state=seed,
            stratify=_stratify(y_train) if kind == "classification" else None,
        )
        pick = np.sort(pick)
        x_compare, y_compare = x_train.iloc[pick], y_train[pick]
    if kind == "regression":
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    class_array = np.array(classes) if classes else None
    records = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. a class with fewer members than folds
        splits = list(splitter.split(x_compare, y_compare))
    for name in METHODS:
        notes: set[str] = set()
        scores, seconds = [], []
        for fit_idx, score_idx in splits:
            model = _pipeline(name, kind, numeric, categorical, seed, max_iter)
            start = time.perf_counter()
            _fit(model, x_compare.iloc[fit_idx], y_compare[fit_idx], notes)
            seconds.append(time.perf_counter() - start)
            scores.append(
                _score(model, kind, x_compare.iloc[score_idx], y_compare[score_idx], class_array)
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

    x_test, y_test = x_all.iloc[test_pos], y_all[test_pos]
    final = _fit(
        _pipeline(chosen, kind, numeric, categorical, seed, max_iter), x_train, y_train, set()
    )
    baseline = _fit(
        _pipeline("baseline", kind, numeric, categorical, seed), x_train, y_train, set()
    )

    residuals = np.empty(0)
    calibration_pos = np.empty(0, dtype=int)
    if kind == "regression":
        held: float | int = CALIBRATION_SHARE
        if large and math.ceil(len(train_pos) * CALIBRATION_SHARE) > CALIBRATION_ROWS:
            held = CALIBRATION_ROWS
        fit_pos, calibration_pos = train_test_split(train_pos, test_size=held, random_state=seed)
        calibration_pos = np.sort(calibration_pos)
        part = _fit(
            _pipeline(chosen, kind, numeric, categorical, seed, max_iter),
            x_all.iloc[np.sort(fit_pos)],
            y_all[np.sort(fit_pos)],
            set(),
        )
        residuals = y_all[calibration_pos] - part.predict(x_all.iloc[calibration_pos])

    index = rows["index"]
    rows = {
        "training": rows["training"],
        "test": rows["test"],
        "calibration": index[calibration_pos],
        "missing_target": rows["missing_target"],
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
        test=_test_report(final, baseline, kind, x_test, y_test, class_array),
        rows=rows,
        folds=int(folds),
        test_share=float(test_share),
        seed=seed,
        _model=final,
        _residuals=np.asarray(residuals, dtype=float),
        _test_x=x_test,
        _test_y=y_test,
        subsample=subsample,
        row_counts={
            "comparison": len(y_compare),
            "final": len(train_pos),
            "calibration": len(calibration_pos),
            "test": len(test_pos),
            "importance": min(len(test_pos), IMPORTANCE_ROWS) if large else len(test_pos),
        },
    )


def _stratify(y: np.ndarray) -> np.ndarray | None:
    """``y`` for a stratified split, or ``None`` when a class has a single row."""
    _, counts = np.unique(y, return_counts=True)
    return y if counts.min() >= 2 else None


def _test_report(
    model: Any,
    baseline: Any,
    kind: str,
    x: pd.DataFrame,
    y: np.ndarray,
    classes: np.ndarray | None,
) -> dict[str, Any]:
    """Scores of the final model and the baseline on the test set."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        log_loss,
        mean_absolute_error,
        r2_score,
        roc_auc_score,
    )

    report: dict[str, Any] = {"n": len(y)}
    if kind == "regression":
        for prefix, m in (("", model), ("baseline_", baseline)):
            pred = m.predict(x)
            report[f"{prefix}mae"] = float(mean_absolute_error(y, pred))
            report[f"{prefix}rmse"] = float(np.sqrt(np.mean((y - pred) ** 2)))
            report[f"{prefix}r_squared"] = float(r2_score(y, pred))
        return report
    assert classes is not None
    prob = _probabilities(model, x, classes)
    predicted = classes[prob.argmax(axis=1)]
    report["accuracy"] = float(accuracy_score(y, predicted))
    report["balanced_accuracy"] = float(balanced_accuracy_score(y, predicted))
    report["log_loss"] = float(log_loss(y, prob, labels=classes))
    if len(classes) == 2:
        report["auc"] = float(roc_auc_score(y == classes[1], prob[:, 1]))
    confusion = pd.crosstab(
        pd.Categorical(y, categories=classes),
        pd.Categorical(predicted, categories=classes),
        dropna=False,
    )
    confusion.index.name, confusion.columns.name = "actual", "predicted"
    report["confusion"] = confusion
    base_prob = _probabilities(baseline, x, classes)
    report["baseline_accuracy"] = float(accuracy_score(y, classes[base_prob.argmax(axis=1)]))
    report["baseline_log_loss"] = float(log_loss(y, base_prob, labels=classes))
    return report
