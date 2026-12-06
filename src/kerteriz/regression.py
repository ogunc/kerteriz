"""Linear and logistic regression on a data table.

:func:`regress` fits ``y`` on a list of columns, encodes categorical columns against their
first level, drops incomplete rows, and returns a :class:`Regression` with the coefficient
table, fit measures, variance inflation factors and diagnostics as data. A fitted linear
regression predicts new rows with intervals and turns the prediction for one row into a
kerteriz :class:`~kerteriz.distributions.Normal`, so it can feed a model input.

This module needs statsmodels, an optional dependency: ``pip install kerteriz[stats]``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from kerteriz.datastats import (
    HypothesisTest,
    StatisticsError,
    TableLike,
    _assumptions,
    _conclusion,
    as_table,
    check_columns,
    fmt,
    is_numeric,
    normality,
)
from kerteriz.distributions import Normal

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = ["Diagnostics", "Regression", "regress"]

INSTALL_HINT = "pip install kerteriz[stats]"
INTERCEPT = "intercept"
KINDS = ("linear", "logistic")
INTERVALS = ("prediction", "confidence", None)
# Rows per block when the design is reduced to its triangular factor, so memory stays bounded.
QR_BLOCK_ROWS = 100_000


def _statsmodels() -> Any:
    """The ``statsmodels.api`` module, or ImportError with the install hint."""
    try:
        import statsmodels.api as sm
    except ImportError as exc:
        raise ImportError(
            f"regression needs statsmodels, an optional dependency; install it with {INSTALL_HINT}"
        ) from exc
    return sm


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Encoding:
    column: str
    levels: tuple[Any, ...]  # first level is the reference

    @property
    def terms(self) -> list[str]:
        return [f"{self.column}[{level}]" for level in self.levels[1:]]


def _levels(series: pd.Series) -> tuple[Any, ...]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(series.dropna())
        return tuple(c for c in series.cat.categories if c in present)
    values = list(pd.unique(series.dropna()))
    try:
        return tuple(sorted(values))
    except TypeError:
        return tuple(sorted(values, key=str))


def _design(
    rows: pd.DataFrame, x: Sequence[str], encodings: Mapping[str, _Encoding]
) -> pd.DataFrame:
    """Intercept, numeric columns as they are and one 0/1 column per non reference level."""
    parts: dict[str, Any] = {INTERCEPT: np.ones(len(rows))}
    for column in x:
        if column in encodings:
            enc = encodings[column]
            unknown = set(rows[column].dropna()) - set(enc.levels)
            if unknown:
                raise StatisticsError(
                    f"column {column!r} has level(s) {sorted(map(str, unknown))} not seen in "
                    f"the fit; known levels: {[str(v) for v in enc.levels]}"
                )
            for level, term in zip(enc.levels[1:], enc.terms, strict=True):
                parts[term] = (rows[column] == level).to_numpy(dtype=float)
        else:
            try:
                parts[column] = rows[column].to_numpy(dtype=float)
            except (TypeError, ValueError):
                raise StatisticsError(f"column {column!r} is not numeric") from None
    return pd.DataFrame(parts, index=rows.index)


# ---------------------------------------------------------------------------
# Least squares by blocks
# ---------------------------------------------------------------------------


def _triangular(x: np.ndarray, last: np.ndarray | None = None) -> np.ndarray:
    """The upper triangular ``R`` of ``x = QR`` (columns), with ``last`` as one more column
    if given, computed block by block so only ``QR_BLOCK_ROWS`` rows are factored at a time;
    ``Q`` is never formed and the columns are never copied as a whole."""
    n = x.shape[0]
    k = x.shape[1] + (last is not None)
    r = np.zeros((0, k))
    for start in range(0, n, QR_BLOCK_ROWS):
        rows = x[start : start + QR_BLOCK_ROWS]
        if last is not None:
            rows = np.column_stack([rows, last[start : start + QR_BLOCK_ROWS]])
        r = np.linalg.qr(np.vstack([r, rows]), mode="r")
    if r.shape[0] < k:  # fewer rows than columns
        r = np.vstack([r, np.zeros((k - r.shape[0], k))])
    return np.triu(r[:k])


def _full_rank(r: np.ndarray) -> np.ndarray | None:
    """The singular values of ``r`` (those of the design), or ``None`` when the design is
    rank deficient by the rule statsmodels applies to its singular values."""
    singular = np.linalg.svd(r, compute_uv=False)
    k = r.shape[1]
    if (
        not np.all(np.isfinite(singular))
        or singular.min() <= singular.max() * k * np.finfo(float).eps
    ):
        return None
    return singular


def _solve_upper(r: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.linalg import solve_triangular

    return solve_triangular(r, b, lower=False)


def _row_norms(x: np.ndarray, r_inverse: np.ndarray) -> np.ndarray:
    """``diag(x (R'R)^-1 x')``, the leverage of each row, by blocks of rows."""
    out = np.empty(x.shape[0])
    for start in range(0, x.shape[0], QR_BLOCK_ROWS):
        part = x[start : start + QR_BLOCK_ROWS] @ r_inverse
        out[start : start + QR_BLOCK_ROWS] = np.einsum("ij,ij->i", part, part)
    return out


def _ols_qr(sm: Any, yv: pd.Series, design: pd.DataFrame) -> tuple[Any, np.ndarray] | None:
    """Ordinary least squares through a block QR factorization: the statsmodels results and
    the inverse of ``R``, or ``None`` when the design is rank deficient. The coefficients,
    their covariance and everything derived from them are those of ``sm.OLS(...).fit()``;
    no pseudo inverse of the design is taken."""
    from statsmodels.regression.linear_model import OLSResults, RegressionResultsWrapper

    model = sm.OLS(yv, design)
    x = np.asarray(model.exog, dtype=float)
    k = x.shape[1]
    augmented = _triangular(x, np.asarray(model.endog, dtype=float))
    r = augmented[:k, :k]
    singular = _full_rank(r)
    if singular is None:
        return None
    r_inverse = _solve_upper(r, np.eye(k))
    params = r_inverse @ augmented[:k, k]
    cov = r_inverse @ r_inverse.T
    model.rank = k
    model.df_model = float(k - model.k_constant)
    model.df_resid = model.nobs - k
    model.normalized_cov_params = cov
    model.wexog_singular_values = singular
    return RegressionResultsWrapper(OLSResults(model, params, normalized_cov_params=cov)), r_inverse


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Diagnostics:
    """Checks of a fitted regression, as data.

    ``residual_normality`` and ``heteroscedasticity`` (Breusch-Pagan) are
    :class:`~kerteriz.datastats.HypothesisTest` results for a linear regression and ``None``
    for a logistic one. ``influential`` lists the rows whose Cook's distance exceeds
    ``cooks_threshold`` (``4 / n``) with their ``cooks_distance`` and ``leverage``, largest
    first; ``cooks_distance`` holds the value of every row.
    """

    residual_normality: HypothesisTest | None
    heteroscedasticity: HypothesisTest | None
    cooks_distance: pd.Series
    cooks_threshold: float
    influential: pd.DataFrame


@dataclass(frozen=True)
class Regression:
    """A fitted regression; see :func:`regress`.

    Attributes
    ----------
    kind:
        ``"linear"`` or ``"logistic"``.
    y, x:
        The outcome column and the predictor columns.
    event:
        Logistic only: the value of ``y`` whose probability is modelled.
    coefficients:
        One row per term (``intercept`` first): ``estimate``, ``std_error``, ``ci_low``,
        ``ci_high`` (at ``level``), ``statistic`` and ``p_value``; logistic also
        ``odds_ratio``.
    fit:
        Fit measures. Linear: ``n``, ``r_squared``, ``adj_r_squared``, ``residual_std``,
        ``aic``, ``bic``, ``f_statistic``, ``f_p_value``. Logistic: ``n``,
        ``pseudo_r_squared`` (McFadden), ``log_likelihood``, ``aic``, ``bic``, ``accuracy``
        (share of rows classified right at probability 0.5).
    residuals, fitted:
        Per row used, with the table's index. Logistic: fitted probabilities and the
        response residuals (0/1 outcome minus probability).
    vif:
        Variance inflation factor per term other than the intercept. Above about 10 the
        term is nearly a combination of the others and its coefficient is unstable.
    encoding:
        One row per categorical column: ``reference`` level and the ``levels`` encoded.
    n, dropped:
        Rows used, and rows dropped because ``y`` or an ``x`` value was missing.
    """

    kind: str
    y: str
    x: tuple[str, ...]
    event: Any
    coefficients: pd.DataFrame
    fit: pd.Series
    residuals: pd.Series
    fitted: pd.Series
    vif: pd.Series
    diagnostics: Diagnostics
    encoding: pd.DataFrame
    n: int
    dropped: int
    level: float
    warnings: tuple[str, ...]
    _model: Any = field(repr=False, compare=False)
    _encodings: Mapping[str, _Encoding] = field(repr=False, compare=False)
    _other: Any = field(default=None, repr=False, compare=False)

    # -- chart ------------------------------------------------------------------------

    def chart(self, intercept: bool = False, title: str | None = None) -> Chart:
        """The coefficients with their confidence intervals as a :class:`kerteriz.Chart`
        (log odds for a logistic regression); the intercept only with ``intercept``."""
        from kerteriz.charts import coefficient_chart

        what = "Regression coefficients" if self.kind == "linear" else "Coefficients (log odds)"
        return coefficient_chart(
            self.coefficients, level=self.level, intercept=intercept, title=title or what
        )

    # -- prediction -------------------------------------------------------------------

    def _rows(self, new_rows: Any) -> pd.DataFrame:
        if isinstance(new_rows, pd.DataFrame):
            rows = new_rows
        elif isinstance(new_rows, pd.Series):
            rows = new_rows.to_frame().T
        elif isinstance(new_rows, Mapping):
            rows = pd.DataFrame([dict(new_rows)])
        else:
            rows = pd.DataFrame(list(new_rows))
        check_columns(rows, self.x)
        if rows[list(self.x)].isna().any().any():
            raise StatisticsError("new rows have missing values in the predictor columns")
        if not len(rows):
            raise StatisticsError("no rows to predict")
        return rows

    def predict(
        self, new_rows: Any, interval: str | None = "prediction", level: float = 0.95
    ) -> pd.DataFrame:
        """Predict ``new_rows`` (a DataFrame, one dict or a list of dicts).

        Linear: column ``prediction`` and, with ``interval="prediction"`` (default), the range
        ``lower`` to ``upper`` in which a single new observation falls with probability
        ``level``; ``interval="confidence"`` gives the narrower range for the mean outcome
        instead, ``None`` neither.

        Logistic: ``probability`` of the event and the ``predicted`` value of ``y`` at 0.5.
        ``interval="confidence"`` adds the ``lower`` and ``upper`` confidence limits of the
        probability; a prediction interval does not apply to a yes or no outcome, so the
        default adds nothing.
        """
        if interval not in INTERVALS:
            raise StatisticsError(
                f"unknown interval {interval!r}; expected 'prediction', 'confidence' or None"
            )
        if not 0 < level < 1:
            raise StatisticsError(f"level must be between 0 and 1, got {level!r}")
        rows = self._rows(new_rows)
        design = _design(rows, self.x, self._encodings)
        frame = self._model.get_prediction(design).summary_frame(alpha=1 - level)
        if self.kind == "linear":
            out = pd.DataFrame({"prediction": frame["mean"].to_numpy()}, index=rows.index)
            if interval is not None:
                prefix = "obs" if interval == "prediction" else "mean"
                out["lower"] = frame[f"{prefix}_ci_lower"].to_numpy()
                out["upper"] = frame[f"{prefix}_ci_upper"].to_numpy()
            return out
        prob = frame["predicted"].to_numpy()
        out = pd.DataFrame(
            {
                "probability": prob,
                "predicted": np.where(prob >= 0.5, self.event, self._other),
            },
            index=rows.index,
        )
        if interval == "confidence":
            out["lower"] = frame["ci_lower"].to_numpy()
            out["upper"] = frame["ci_upper"].to_numpy()
        return out

    def distribution(self, new_row: Any) -> Normal:
        """The predicted value of one row as a kerteriz :class:`Normal` (linear only).

        Its mean is the prediction and its std combines the uncertainty of the fitted mean
        with the residual spread, ``sqrt(se_mean**2 + residual_std**2)``: the spread of a
        single new observation. The exact prediction interval uses a t distribution with the
        residual degrees of freedom; with many rows the two agree closely.
        """
        if self.kind != "linear":
            raise StatisticsError("distribution() needs a linear regression")
        rows = self._rows(new_row)
        if len(rows) != 1:
            raise StatisticsError(f"distribution() takes one row, got {len(rows)}")
        design = _design(rows, self.x, self._encodings)
        pred = self._model.get_prediction(design)
        mean = float(np.asarray(pred.predicted_mean)[0])
        se = float(np.asarray(pred.se_mean)[0])
        return Normal(mean, math.sqrt(se**2 + float(self._model.scale)))

    # -- text -------------------------------------------------------------------------

    def text(self) -> str:
        """A short plain summary."""
        pct = f"{self.level:.0%}"
        head = f"{self.kind.capitalize()} regression of {self.y} on {', '.join(self.x)}"
        lines = [f"{head} ({self.n} rows used, {self.dropped} dropped for missing values)"]
        f = self.fit
        if self.kind == "linear":
            lines.append(
                f"R squared {f['r_squared']:.3f} (adjusted {f['adj_r_squared']:.3f}): the "
                f"columns account for {f['r_squared']:.0%} of the variation in {self.y}; "
                f"residual std {fmt(f['residual_std'])}"
            )
        else:
            lines.append(
                f"Modelled: probability that {self.y} is {self.event!r}; pseudo R squared "
                f"{f['pseudo_r_squared']:.3f}, {f['accuracy']:.0%} of rows classified right"
            )
        for row in self.encoding.itertuples():
            lines.append(f"{row.Index}: compared with reference level {row.reference!r}")
        if self.kind == "logistic":
            lines.append(f"Odds ratios ({pct} intervals; x 1 means no effect):")
        else:
            lines.append(f"Coefficients ({pct} intervals):")
        for term, row in self.coefficients.iterrows():
            p = "p < 0.001" if row["p_value"] < 0.001 else f"p = {row['p_value']:.3f}"
            ci = f"{fmt(row['ci_low'])} to {fmt(row['ci_high'])}"
            if self.kind == "logistic":
                low, high = math.exp(row["ci_low"]), math.exp(row["ci_high"])
                what = "odds" if term == INTERCEPT else "odds x"
                lines.append(
                    f"  {term}: {what} {fmt(row['odds_ratio'])} ({fmt(low)} to {fmt(high)}, {p})"
                )
            else:
                lines.append(f"  {term}: {fmt(row['estimate'])} ({ci}, {p})")
        high = self.vif[self.vif > 10]
        if len(high):
            lines.append(
                "Variance inflation above 10 (unstable coefficients): " + ", ".join(high.index)
            )
        d = self.diagnostics
        if d.heteroscedasticity is not None and d.heteroscedasticity.significant:
            lines.append("The spread of the residuals changes with the predictors.")
        if d.residual_normality is not None and d.residual_normality.significant:
            lines.append("The residuals depart from a normal distribution.")
        if len(d.influential):
            lines.append(f"{len(d.influential)} influential row(s) by Cook's distance.")
        lines.extend(f"Warning: {w}" for w in self.warnings)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def regress(
    table: TableLike,
    y: str,
    x: Sequence[str] | str,
    kind: str = "linear",
    *,
    level: float = 0.95,
) -> Regression:
    """Fit a regression of column ``y`` on the columns ``x``.

    ``kind="linear"`` fits ordinary least squares to a numeric ``y``; ``kind="logistic"``
    models the probability of the second value of a ``y`` with exactly two values (in sort
    order, so ``1``, ``True`` or ``"yes"``). Numeric ``x`` columns enter as they are; other
    columns are encoded with one 0/1 term per level, the first level (in sort order, or the
    category order) being the reference. Rows with a missing ``y`` or ``x`` value are
    dropped and counted. Coefficient intervals are at ``level``.
    """
    sm = _statsmodels()
    if kind not in KINDS:
        raise StatisticsError(f"unknown kind {kind!r}; expected 'linear' or 'logistic'")
    if not 0 < level < 1:
        raise StatisticsError(f"level must be between 0 and 1, got {level!r}")
    xs = [x] if isinstance(x, str) else list(x)
    df = as_table(table, [y, *xs])
    if not xs:
        raise StatisticsError("x needs at least one column")
    if len(set(xs)) != len(xs):
        raise StatisticsError(f"x lists a column more than once: {xs}")
    if y in xs:
        raise StatisticsError(f"column {y!r} cannot be both y and in x")
    check_columns(df, [y, *xs])

    data = df[[y, *xs]]
    keep = data.notna().all(axis=1)
    dropped = int((~keep).sum())
    if dropped:
        data = data[keep]

    event = other = None
    if kind == "linear":
        if not is_numeric(df[y]):
            raise StatisticsError(f"column {y!r} is not numeric (dtype {df[y].dtype})")
        yv = data[y].astype(float)
    else:
        values = _levels(data[y])
        if len(values) != 2:
            raise StatisticsError(
                f"logistic regression needs y with exactly 2 values; {y!r} has {len(values)}"
            )
        other, event = values
        yv = (data[y] == event).astype(float)

    encodings: dict[str, _Encoding] = {}
    for column in xs:
        if not is_numeric(df[column]):
            levels = _levels(data[column])
            if len(levels) < 2:
                raise StatisticsError(
                    f"categorical column {column!r} needs at least 2 levels, got {list(levels)}"
                )
            encodings[column] = _Encoding(column, levels)
    design = _design(data, xs, encodings)
    n, k = design.shape
    if n <= k:
        raise StatisticsError(
            f"{n} complete rows are too few for {k} coefficients; a regression needs more "
            "rows than coefficients"
        )

    caught: list[str] = []
    r_inverse = None
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        if kind == "linear":
            qr = _ols_qr(sm, yv, design)
            if qr is not None:
                model, r_inverse = qr
            else:  # rank deficient: the pseudo inverse gives the minimum norm solution
                model = sm.OLS(yv, design).fit()
        else:
            try:
                model = sm.Logit(yv, design).fit(disp=0)
            except np.linalg.LinAlgError as exc:
                raise StatisticsError(f"logistic regression failed: {exc}") from None
            # NumPy in Pyodide returns NaN from a singular solve where native NumPy raises
            if not np.isfinite(np.asarray(model.params, dtype=float)).all():
                raise StatisticsError("logistic regression failed: Singular matrix")
    for w in record:
        caught.append(str(w.message).splitlines()[0])

    ci = model.conf_int(alpha=1 - level)
    coefficients = pd.DataFrame(
        {
            "estimate": model.params,
            "std_error": model.bse,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "statistic": model.tvalues,
            "p_value": model.pvalues,
        }
    )
    coefficients.index.name = "term"
    if kind == "logistic":
        coefficients["odds_ratio"] = np.exp(coefficients["estimate"])

    if kind == "linear":
        fit = pd.Series(
            {
                "n": n,
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
                "residual_std": math.sqrt(float(model.scale)),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "f_statistic": float(model.fvalue),
                "f_p_value": float(model.f_pvalue),
            },
            dtype=float,
        )
        fitted = pd.Series(np.asarray(model.fittedvalues), index=data.index, name="fitted")
        residuals = pd.Series(np.asarray(model.resid), index=data.index, name="residual")
        if r_inverse is not None:
            influence = _linear_influence(model, r_inverse, residuals.to_numpy())
        else:
            influence = model.get_influence()
    else:
        prob = np.asarray(model.predict(design))
        fit = pd.Series(
            {
                "n": n,
                "pseudo_r_squared": float(model.prsquared),
                "log_likelihood": float(model.llf),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "accuracy": float(np.mean((prob >= 0.5) == (yv.to_numpy() == 1))),
            },
            dtype=float,
        )
        fitted = pd.Series(prob, index=data.index, name="probability")
        residuals = pd.Series(yv.to_numpy() - prob, index=data.index, name="residual")
        influence = _logistic_influence(
            np.asarray(model.model.exog, dtype=float), yv.to_numpy(), prob
        )

    values = np.asarray(model.model.exog, dtype=float)  # the design as the fit holds it
    vif = _vif(design, values)
    diagnostics = _diagnostics(kind, design, residuals, influence, n, r_inverse, values)
    encoding = pd.DataFrame(
        [
            {
                "column": e.column,
                "reference": e.levels[0],
                "levels": ", ".join(map(str, e.levels)),
                "terms": ", ".join(e.terms),
            }
            for e in encodings.values()
        ],
        columns=["column", "reference", "levels", "terms"],
    ).set_index("column")
    return Regression(
        kind=kind,
        y=y,
        x=tuple(xs),
        event=event,
        coefficients=coefficients,
        fit=fit,
        residuals=residuals,
        fitted=fitted,
        vif=vif,
        diagnostics=diagnostics,
        encoding=encoding,
        n=n,
        dropped=dropped,
        level=level,
        warnings=tuple(dict.fromkeys(caught)),
        _model=model,
        _encodings=encodings,
        _other=other,
    )


@dataclass(frozen=True)
class _Influence:
    """Cook's distance and leverage, in the shape statsmodels' influence objects give."""

    cooks_distance: tuple[np.ndarray, None]
    hat_matrix_diag: np.ndarray


def _cooks(resid: np.ndarray, scale: float, leverage: np.ndarray, k: int) -> np.ndarray:
    """Cook's distance from (Pearson) residuals, as statsmodels computes it."""
    with np.errstate(divide="ignore", invalid="ignore"):
        studentized = resid / np.sqrt(scale) / np.sqrt(1 - leverage)
        return studentized**2 / k * (leverage / (1 - leverage))


def _linear_influence(model: Any, r_inverse: np.ndarray, resid: np.ndarray) -> _Influence:
    """Leverage and Cook's distance of a linear fit from ``R``, without the hat matrix."""
    x = np.asarray(model.model.exog, dtype=float)
    leverage = _row_norms(x, r_inverse)
    cooks = _cooks(resid, float(model.scale), leverage, x.shape[1])
    return _Influence((cooks, None), leverage)


def _logistic_influence(x: np.ndarray, y: np.ndarray, prob: np.ndarray) -> _Influence:
    """Leverage and Cook's distance of a logistic fit, as statsmodels' GLM influence gives
    them (Pearson residuals, the hat matrix of the weighted design), without the hat matrix
    or a pseudo inverse of the design."""
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = prob * (1 - prob)
        pearson = (y - prob) / np.sqrt(weight)
        weighted = np.sqrt(weight)[:, None] * x
        r = _triangular(weighted)
        if _full_rank(r) is None:
            leverage = (weighted * np.linalg.pinv(weighted).T).sum(1)
        else:
            leverage = _row_norms(weighted, _solve_upper(r, np.eye(x.shape[1])))
    return _Influence((_cooks(pearson, 1.0, leverage, x.shape[1]), None), leverage)


def _vif(design: pd.DataFrame, values: np.ndarray | None = None) -> pd.Series:
    """Variance inflation factor of each non intercept term: ``1 / (1 - R2)`` of that term
    regressed on all the others (intercept included).

    That equals the term's centred sum of squares times the diagonal entry of
    ``(X'X)^-1``, which the triangular factor of the design gives without refitting; a
    rank deficient design falls back to statsmodels' refits."""
    if values is None:
        values = design.to_numpy(dtype=float)
    terms = [c for c in design.columns if c != INTERCEPT]
    r = _triangular(values)
    if _full_rank(r) is not None and INTERCEPT in design.columns:
        r_inverse = _solve_upper(r, np.eye(r.shape[0]))
        diagonal = np.einsum("ij,ij->i", r_inverse, r_inverse)
        vif = []
        for t in terms:
            j = design.columns.get_loc(t)
            column = values[:, j]
            centred = float(np.sum((column - column.mean()) ** 2))
            vif.append(centred * float(diagonal[j]))
        return pd.Series(vif, index=pd.Index(terms, name="term"), name="vif", dtype=float)

    from statsmodels.stats.outliers_influence import variance_inflation_factor

    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        vif = [float(variance_inflation_factor(values, design.columns.get_loc(t))) for t in terms]
    return pd.Series(vif, index=pd.Index(terms, name="term"), name="vif", dtype=float)


def _diagnostics(
    kind: str,
    design: pd.DataFrame,
    residuals: pd.Series,
    influence: Any,
    n: int,
    r_inverse: np.ndarray | None = None,
    values: np.ndarray | None = None,
) -> Diagnostics:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cooks = pd.Series(
            np.asarray(influence.cooks_distance[0]), index=residuals.index, name="cooks_distance"
        )
        leverage = pd.Series(
            np.asarray(influence.hat_matrix_diag), index=residuals.index, name="leverage"
        )
    threshold = 4 / n
    flagged = cooks > threshold
    influential = (
        pd.DataFrame({"cooks_distance": cooks[flagged], "leverage": leverage[flagged]})
        .sort_values("cooks_distance", ascending=False)
        .rename_axis("row")
    )
    resid_normality = hetero = None
    if kind == "linear":
        try:
            resid_normality = normality(pd.DataFrame({"residuals": residuals}), "residuals")
        except StatisticsError:
            resid_normality = None
        hetero = _breusch_pagan(design, residuals, r_inverse is not None, values)
    return Diagnostics(resid_normality, hetero, cooks, threshold, influential)


def _lagrange_multiplier(x: np.ndarray, residuals: pd.Series) -> float:
    """Koenker's Breusch-Pagan statistic, ``n R2`` of the squared residuals regressed on the
    design ``x``, with the residual sum of squares read off the triangular factor."""
    u = residuals.to_numpy(dtype=float) ** 2
    k = x.shape[1]
    r = _triangular(x, u)
    rss = float(r[k, k] ** 2)
    tss = float(np.sum((u - u.mean()) ** 2))
    return len(u) * (1 - rss / tss)


def _breusch_pagan(
    design: pd.DataFrame,
    residuals: pd.Series,
    by_blocks: bool = True,
    values: np.ndarray | None = None,
) -> HypothesisTest | None:
    from scipy import stats
    from statsmodels.stats.diagnostic import het_breuschpagan

    if np.allclose(residuals.to_numpy(), 0):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if by_blocks:
            x = design.to_numpy(dtype=float) if values is None else values
            lm = _lagrange_multiplier(x, residuals)
            p = float(stats.chi2.sf(lm, design.shape[1] - 1))
        else:
            lm, p, _, _ = het_breuschpagan(residuals.to_numpy(), design.to_numpy())
    alpha = 0.05
    return HypothesisTest(
        name="Breusch-Pagan test of constant residual variance",
        statistic_name="LM",
        statistic=float(lm),
        p_value=float(p),
        df=float(design.shape[1] - 1),
        effect_name=None,
        effect_size=None,
        estimate_name=None,
        estimate=None,
        ci=None,
        n={"residuals": len(residuals)},
        dropped=0,
        assumptions=_assumptions([]),
        alpha=alpha,
        conclusion=_conclusion(
            float(p),
            alpha,
            "that the spread of the residuals changes with the predictors",
            "the residual spread is constant",
        ),
    )
