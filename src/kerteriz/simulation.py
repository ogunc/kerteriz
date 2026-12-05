"""Run a model: sample its inputs, evaluate its outputs and keep everything in a :class:`Result`.

Example::

    from kerteriz import Model, simulate

    model = Model.from_yaml("examples/project_cost/model.yaml")
    result = simulate(model, n=10_000, seed=42)
    print(result.summary())

A run is fully described by the model, ``n``, ``method`` and ``seed``. When no seed is given a
random one is drawn and recorded in :attr:`Result.info`, so every run can be repeated.

:meth:`Result.save` writes a folder with ``samples.parquet``, ``run.json`` and ``model.yaml``
(plus copies of the model's data files under ``data/``); :meth:`Result.load` reads it back and
:meth:`Result.rerun` repeats the run.

:meth:`kerteriz.DecisionTree.simulate` returns the same :class:`Result`; its folder holds
``tree.yaml`` in place of ``model.yaml``.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from kerteriz import statistics
from kerteriz.model import Model, ModelError
from kerteriz.sampling import METHODS, sample

if TYPE_CHECKING:
    from kerteriz.charts import Chart
    from kerteriz.decision_tree import DecisionTree
    from kerteriz.schedule import Schedule

__all__ = ["Result", "simulate"]

SAMPLES_FILE = "samples.parquet"
RUN_FILE = "run.json"
MODEL_FILE = "model.yaml"
TREE_FILE = "tree.yaml"
SCHEDULE_FILE = "schedule.yaml"
DATA_FOLDER = "data"


def _check_seed(seed: Any) -> int:
    if seed is None:
        return secrets.randbits(32)
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer or None, got {seed!r}")
    return int(seed)


def _version() -> str:
    from kerteriz import __version__

    return __version__


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Replace NaN and infinities (not valid JSON) by None, recursively."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def simulate(model: Model, n: int = 10_000, method: str = "lhs", seed: int | None = None) -> Result:
    """Sample the model's inputs, evaluate its outputs and return a :class:`Result`.

    Parameters
    ----------
    model:
        A :class:`kerteriz.Model`.
    n:
        Number of samples.
    method:
        ``"lhs"`` (Latin hypercube, default) or ``"mc"`` (plain Monte Carlo).
    seed:
        Non-negative integer seed. ``None`` draws a random seed; the seed used is recorded in
        ``result.info["seed"]`` either way. The same model, ``n``, ``method`` and ``seed``
        give identical samples.
    """
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    seed = _check_seed(seed)
    n = int(n)

    distributions = model.distributions()
    if not distributions and not model.output_names:
        raise ValueError(f"model {model.name!r} has no uncertain inputs and no outputs")
    correlation = model.correlation()
    draws = (
        sample(distributions, n, method=method, seed=seed, correlation=correlation)
        if distributions
        else {}
    )
    outputs = model.evaluate(draws)

    columns: dict[str, np.ndarray] = dict(draws)
    for name, values in outputs.items():
        columns[name] = np.broadcast_to(values, (n,)).copy()
    samples = pd.DataFrame(columns, index=pd.RangeIndex(n))

    info = {
        "model": model.name,
        "n": n,
        "method": method,
        "seed": seed,
        "kerteriz_version": _version(),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": list(distributions),
        "outputs": list(outputs),
        "constants": dict(model.constants()),
        **({"decisions": model.decisions()} if model.decision_names else {}),
        "correlation": correlation.to_dict() if correlation is not None else None,
        "fits": {
            name: {
                "family": fr.best_name,
                "parameters": fr.best.params,
                "criterion": fr.criterion,
                "n_values": int(fr.values.size),
            }
            for name, fr in model.fits().items()
        },
    }
    return Result(samples, info, model=model)


class Result:
    """The outcome of :func:`simulate` or of :meth:`kerteriz.DecisionTree.simulate`.

    Attributes
    ----------
    samples:
        DataFrame with one column per sampled input and per output (constants excluded), one
        row per sample.
    info:
        Run information: model name, ``n``, ``method``, ``seed``, kerteriz version, UTC
        timestamp, input names, output names, the constant inputs and the correlation
        (method, ``df``, names, requested and used matrix; ``None`` without correlations) and,
        per fitted input, the chosen family and its parameters.
    model:
        The model that was run, or ``None`` when it is not available (a loaded result whose
        model has Python callable outputs, or a decision tree run).
    tree:
        The decision tree that was simulated, or ``None`` for a model run. For a tree run
        :attr:`info` also holds ``kind`` (``"decision_tree"``), ``mode``, ``outcomes`` and
        ``base_value``; the inputs are the uncertain parameters and the outputs ``value``
        and, with outcomes, ``payoff``.
    schedule:
        The schedule that was simulated, or ``None``. For a schedule run :attr:`info` also
        holds ``kind`` (``"schedule"``), ``tasks``, ``risks`` and ``start``; see
        :meth:`kerteriz.Schedule.simulate`.
    """

    def __init__(
        self,
        samples: pd.DataFrame,
        info: dict[str, Any],
        model: Model | None = None,
        tree: DecisionTree | None = None,
        schedule: Schedule | None = None,
    ) -> None:
        self.samples = samples
        self.info = info
        self.model = model
        self.tree = tree
        self.schedule = schedule
        self._saved: tuple[Path, dict[str, Any]] | None = None

    # -- run info -----------------------------------------------------------

    @property
    def n(self) -> int:
        return int(self.info["n"])

    @property
    def method(self) -> str:
        return str(self.info["method"])

    @property
    def seed(self) -> int:
        return int(self.info["seed"])

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self.info["inputs"])

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.info["outputs"])

    @property
    def names(self) -> tuple[str, ...]:
        """Every variable in :attr:`samples`: sampled inputs, then outputs."""
        return tuple(self.samples.columns)

    def values(self, name: str) -> np.ndarray:
        """Samples of one input or output as a NumPy array."""
        if name not in self.samples.columns:
            known = ", ".join(self.samples.columns)
            constants = self.info.get("constants") or {}
            hint = " (a constant, not sampled)" if name in constants else ""
            raise KeyError(f"no variable {name!r} in this result{hint}; known: {known}")
        return self.samples[name].to_numpy()

    # -- statistics ---------------------------------------------------------

    def correlation(
        self, kind: str = "spearman", names: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Achieved correlation matrix of the samples, ``"spearman"`` (rank) or ``"pearson"``.

        Covers every input and output (booleans as 0/1), or only ``names``. A variable with a
        single value has no correlation (``NaN``).
        """
        if kind not in ("spearman", "pearson"):
            raise ValueError(f"kind must be 'spearman' or 'pearson', got {kind!r}")
        columns = list(self.samples.columns) if names is None else list(names)
        for name in columns:
            self.values(name)  # clear error for unknown names
        return self.samples[columns].astype(float).corr(method=kind)

    def summary(
        self, percentiles: Sequence[float] = statistics.DEFAULT_PERCENTILES
    ) -> pd.DataFrame:
        """One row per variable: mean, std, min, max, skewness, kurtosis, sem (standard error
        of the mean) and the percentiles as columns ``p5``, ``p10``, ... Boolean outputs count
        as 0/1, so their mean is a probability."""
        return statistics.summarize(self.samples, percentiles)

    def percentile(self, name: str, q: float | Sequence[float]) -> float | np.ndarray:
        """Percentile(s) ``q`` (0 to 100) of one variable."""
        return statistics.percentile(self.values(name), q)

    def value_at(self, name: str, probability: float | Sequence[float]) -> float | np.ndarray:
        """Value ``x`` of one variable with ``P(X <= x) = probability`` (0 to 1)."""
        return statistics.value_at(self.values(name), probability)

    def probability(self, expression: str) -> float:
        """Fraction of samples for which a condition is true, such as ``"total > 200"`` or
        ``"total > 200 and delay > 5"``. Uses the safe expression evaluator; inputs, outputs
        and constants can be named."""
        env: dict[str, Any] = {c: self.samples[c].to_numpy() for c in self.samples.columns}
        env.update(self.info.get("constants") or {})
        return statistics.probability(expression, env)

    def confidence_interval(self, name: str, level: float = 0.95) -> tuple[float, float]:
        """Confidence interval ``(low, high)`` of the mean of one variable."""
        return statistics.confidence_interval(self.values(name), level)

    def histogram(self, name: str, bins: int = 50) -> statistics.Histogram:
        """Equal width histogram of one variable: ``(edges, counts)``."""
        return statistics.histogram(self.values(name), bins)

    def cdf(self, name: str) -> statistics.CDF:
        """Empirical cdf of one variable: ``(values, probabilities)``, values sorted."""
        return statistics.cdf(self.values(name))

    def convergence(self, name: str, statistic: str = "mean", steps: int = 20) -> pd.DataFrame:
        """Running statistic (``"mean"``, ``"std"`` or ``"p90"`` style) of one variable at
        ``steps`` evenly spaced sample counts, as a DataFrame with columns ``n`` and
        ``value``."""
        return statistics.convergence(self.values(name), statistic, steps)

    def is_converged(self, name: str, statistic: str = "mean", tolerance: float = 0.01) -> bool:
        """True when the running statistic changes by at most ``tolerance`` (relative to its
        final value) over the last quarter of the run."""
        return statistics.is_converged(self.values(name), statistic, tolerance)

    # -- sensitivity ----------------------------------------------------------

    def sensitivity(self, output: str) -> pd.DataFrame:
        """Which inputs drive ``output``, from the existing samples (no extra model runs).

        One row per sampled input, most important first: ``spearman`` (rank correlation with
        the output), ``src`` and ``srrc`` (standardized regression coefficients on values and
        on ranks), ``contribution`` (``srrc**2`` normalized to sum to 1),
        ``signed_contribution`` and ``note``. The R squared of both regressions are in
        ``table.attrs["r_squared"]`` and ``table.attrs["r_squared_rank"]``. See
        :func:`kerteriz.sensitivity.sample_sensitivity`.
        """
        from kerteriz.sensitivity import sample_sensitivity

        return sample_sensitivity(self.samples, self.input_names, self.output_names, output)

    def tornado(
        self, output: str, statistic: str = "mean", low: float = 10, high: float = 90
    ) -> pd.DataFrame:
        """Output ``statistic`` over the samples where each input is at or below its ``low``
        percentile and at or above its ``high`` percentile, with columns ``input``,
        ``low_value``, ``high_value``, ``base``, ``swing`` and ``note``, sorted by
        ``|swing|``. See :func:`kerteriz.sensitivity.sample_tornado`."""
        from kerteriz.sensitivity import sample_tornado

        return sample_tornado(
            self.samples, self.input_names, self.output_names, output, statistic, low, high
        )

    # -- charts -------------------------------------------------------------

    def chart(self, name: str | None = None, kind: str = "histogram", **options: Any) -> Chart:
        """A chart of one variable (default: the first output) as a :class:`kerteriz.Chart`.

        ``kind``:

        - ``"histogram"`` (default): ``bins``, ``percentiles`` to mark (default 10, 50, 90)
          and an optional ``target`` with the probability on each side of it;
        - ``"cumulative"``: the cumulative curve, ``percentiles`` to mark;
        - ``"overlay"``: ``compare``, a list of other variable names or other results (of
          the same variable), as cumulative curves or ``style="histogram"``;
        - ``"convergence"``: the running ``statistic`` (``"mean"``, ``"std"``, ``"p90"``);
        - ``"tornado"``: of an output, from the samples (``statistic``, ``low``, ``high``)
          or with ``method="one_at_a_time"`` on the model (``low``, ``high``, ``base``);
        - ``"contribution"``: contribution of each input to the variance of an output;
        - ``"spider"``: of an output, each input alone through ``percentiles`` (needs the
          model);
        - ``"scatter"``: this variable against ``y`` as a binned density, with the achieved
          rank correlation.

        Every kind takes ``title``. ``chart.data`` holds the numbers drawn.
        """
        from kerteriz.charts import result_chart

        return result_chart(self, name, kind, **options)

    # -- save, load, rerun --------------------------------------------------

    def save(self, folder: str | PathLike[str]) -> Path:
        """Write the result to ``folder`` (created if needed) and return its path.

        Files:

        - ``samples.parquet``: :attr:`samples`
        - ``run.json``: :attr:`info`, the :meth:`summary` table and how the model was saved
        - ``model.yaml``: the model, with each data file copied to ``data/<source><ext>`` and
          its path rewritten to that copy, so the folder is self contained
        - ``tree.yaml`` in place of ``model.yaml`` for a decision tree run
        - ``schedule.yaml`` in place of ``model.yaml`` for a schedule run

        A model with Python callable outputs cannot be written as YAML: ``model.yaml`` is then
        skipped, ``run.json`` says so, and a loaded copy cannot be rerun.
        """
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.samples.to_parquet(out / SAMPLES_FILE, index=False)

        model_file: str | None = None
        model_note: str | None = None
        tree_file: str | None = None
        schedule_file: str | None = None
        data_files: dict[str, Any] = {}
        if self.tree is not None:
            self.tree.to_yaml(out / TREE_FILE)
            tree_file = TREE_FILE
        elif self.schedule is not None:
            self.schedule.to_yaml(out / SCHEDULE_FILE)
            schedule_file = SCHEDULE_FILE
        elif self.model is None:
            model_note = "model not available; model.yaml not written"
        else:
            try:
                self.model.to_yaml()
            except ModelError as exc:
                model_note = f"model.yaml not written: {exc}"
            else:
                model_file = MODEL_FILE
                data_files = self._write_model(out)
        if model_file is None:
            (out / MODEL_FILE).unlink(missing_ok=True)  # never leave a stale model behind
        if tree_file is None:
            (out / TREE_FILE).unlink(missing_ok=True)
        if schedule_file is None:
            (out / SCHEDULE_FILE).unlink(missing_ok=True)

        run = {
            "run": self.info,
            "model_file": model_file,
            "model_note": model_note,
            "tree_file": tree_file,
            "schedule_file": schedule_file,
            "data_files": data_files,
            "summary": self.summary().to_dict(orient="index"),
        }
        text = json.dumps(_json_safe(run), indent=2, ensure_ascii=False, allow_nan=False)
        (out / RUN_FILE).write_text(text + "\n", encoding="utf-8")
        return out

    def _write_model(self, out: Path) -> dict[str, Any]:
        assert self.model is not None
        return write_model(self.model, out)

    @classmethod
    def load(cls, folder: str | PathLike[str]) -> Result:
        """Read a result written by :meth:`save`. All statistics work on it; it can be
        rerun when the folder holds ``model.yaml``, ``tree.yaml`` or ``schedule.yaml``."""
        src = Path(folder)
        run_path = src / RUN_FILE
        if not run_path.is_file():
            raise FileNotFoundError(f"no {RUN_FILE} in {src}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        samples = pd.read_parquet(src / SAMPLES_FILE)
        model = None
        if run.get("model_file"):
            model = Model.from_yaml(src / run["model_file"])
        tree = None
        if run.get("tree_file"):
            from kerteriz.decision_tree import DecisionTree

            tree = DecisionTree.from_yaml(src / run["tree_file"])
        schedule = None
        if run.get("schedule_file"):
            from kerteriz.schedule import Schedule

            schedule = Schedule.from_yaml(src / run["schedule_file"])
        result = cls(samples, run["run"], model=model, tree=tree, schedule=schedule)
        result._saved = (src, run)
        return result

    def rerun(self) -> Result:
        """Run the same model again with the same ``n``, ``method`` and ``seed``.

        Gives identical samples. For a loaded result the data files are checked against the
        hashes recorded at save time first. A decision tree run is repeated with the same
        ``mode`` and ``outcomes`` as well, and a schedule run from its schedule.
        """
        if self.tree is not None:
            return self.tree.simulate(
                self.n,
                self.method,
                self.seed,
                mode=self.info["mode"],
                outcomes=bool(self.info["outcomes"]),
            ).result
        if self.schedule is not None:
            return self.schedule.simulate(self.n, self.method, self.seed).result
        if self.model is None:
            note = self._saved[1].get("model_note") if self._saved else None
            raise ValueError(
                "this result cannot be rerun: its model is not available"
                + (f" ({note})" if note else "")
            )
        if self._saved is not None:
            folder, run = self._saved
            for source, entry in (run.get("data_files") or {}).items():
                if _sha256(folder / entry["path"]) != entry["sha256"]:
                    raise ValueError(
                        f"data file {entry['path']!r} for source {source!r} changed since the "
                        "result was saved"
                    )
        return simulate(self.model, self.n, self.method, self.seed)

    def __repr__(self) -> str:
        return (
            f"Result(model={self.info['model']!r}, n={self.n}, method={self.method!r}, "
            f"seed={self.seed}, inputs={list(self.input_names)}, "
            f"outputs={list(self.output_names)})"
        )


def write_model(model: Model, out: Path) -> dict[str, Any]:
    """Write ``model`` to ``out/model.yaml`` with each data file copied to
    ``out/data/<source><ext>`` and its path rewritten to that copy. Returns, per data source,
    the saved path, the original path and the SHA-256 hash of the copy."""
    d = model.to_dict()
    data_files: dict[str, Any] = {}
    sources = d.get("data") or {}
    if sources:
        (out / DATA_FOLDER).mkdir(exist_ok=True)
    for source, entry in sources.items():
        original = Path(entry["path"])
        src = original if original.is_absolute() else model.base_dir / original
        saved = f"{DATA_FOLDER}/{source}{src.suffix.lower()}"
        target = out / saved
        if src.resolve() != target.resolve():
            shutil.copyfile(src, target)
        entry["path"] = saved
        data_files[source] = {
            "path": saved,
            "original_path": str(original.as_posix()),
            "sha256": _sha256(target),
        }
    # validate the rewritten model against the copied files before writing it
    Model.from_dict(d, base_dir=out).to_yaml(out / MODEL_FILE)
    return data_files
