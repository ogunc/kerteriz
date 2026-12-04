"""Declarative models: a YAML (or dict) file of data sources, inputs and output formulas.

Example file::

    name: project_cost
    description: Total cost of a small project
    data:
      history:
        path: data/history.csv        # relative to the model file; csv or parquet
    inputs:
      labour:   {type: pert, low: 80, mode: 100, high: 150}
      material: {type: normal, mean: 50, std: 5}
      delay:    {type: empirical, data: history, column: delay_days}
      rate:     12.5                   # a plain number is a constant
    correlations:                      # optional; Spearman rank correlations
      method: iman_conover
      pairs:
        - {between: [labour, material], value: 0.6}
    outputs:
      total: labour + material + delay * rate
      over_budget: total > 200

:meth:`Model.distributions` gives the uncertain inputs ready for :func:`kerteriz.sample`, and
:meth:`Model.evaluate` computes every output for given input arrays.
"""

from __future__ import annotations

import inspect
import json
import keyword
from collections.abc import Callable, Mapping
from graphlib import CycleError, TopologicalSorter
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from kerteriz.correlation import DEPENDENCE_METHODS, Correlation
from kerteriz.data import DataSourceError, load_table, table_column
from kerteriz.distributions import Distribution, Empirical, distribution_types, from_dict
from kerteriz.expressions import FUNCTIONS, Expression, parse
from kerteriz.fitting import FitResult, fit

__all__ = [
    "CorrelationPairSpec",
    "CorrelationsSpec",
    "DataSourceSpec",
    "DistributionSpec",
    "Model",
    "ModelError",
    "ModelSpec",
]


class ModelError(ValueError):
    """A model file or model definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------

FIT_TYPE = "fit"
DistributionType = Literal[distribution_types() + (FIT_TYPE,)]  # type: ignore[valid-type]


class DataSourceSpec(BaseModel):
    """A tabular data file."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to a CSV or Parquet file, relative to the model file.",
        min_length=1,
    )


class DistributionSpec(BaseModel):
    """A distribution in dict form: ``type`` plus that distribution's parameters.

    ``empirical`` inputs take either ``values`` or a ``data`` source name and a ``column``.
    ``fit`` inputs take a ``data`` source name and a ``column``, and optionally
    ``candidates`` (family names) and ``criterion`` (``aic``, ``bic`` or ``ks``); the best
    fitting family is chosen when the model is loaded.
    """

    model_config = ConfigDict(extra="allow")

    type: DistributionType = Field(description="Distribution type.")


Constant = StrictInt | StrictFloat

CorrelationMethod = Literal[DEPENDENCE_METHODS]  # type: ignore[valid-type]


class CorrelationPairSpec(BaseModel):
    """A rank correlation between two inputs."""

    model_config = ConfigDict(extra="forbid")

    between: list[str] = Field(
        description="The two distribution inputs.", min_length=2, max_length=2
    )
    value: float = Field(description="Spearman rank correlation.", ge=-1, le=1, strict=True)


class CorrelationsSpec(BaseModel):
    """Rank correlations between distribution inputs. Pairs not listed are 0."""

    model_config = ConfigDict(extra="forbid")

    method: CorrelationMethod = Field(  # type: ignore[valid-type]
        default="iman_conover", description="Dependence method."
    )
    df: float | None = Field(
        default=None, description="Degrees of freedom, t_copula only.", gt=0, strict=True
    )
    adjust: bool = Field(
        default=False,
        description="Replace an invalid matrix by the nearest valid one instead of failing.",
        strict=True,
    )
    pairs: list[CorrelationPairSpec] = Field(description="Correlated pairs.", min_length=1)


class ModelSpec(BaseModel):
    """The model file format."""

    model_config = ConfigDict(
        extra="forbid",
        title="kerteriz model",
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    name: str = Field(description="Model name.", min_length=1)
    description: str = Field(default="", description="Free text description.")
    data: dict[str, DataSourceSpec] = Field(default_factory=dict, description="Named data sources.")
    inputs: dict[str, Constant | DistributionSpec] = Field(
        default_factory=dict,
        description="Inputs: a plain number is a constant, a dict is a distribution.",
    )
    correlations: CorrelationsSpec | None = Field(
        default=None, description="Rank correlations between distribution inputs."
    )
    outputs: dict[str, str] = Field(
        default_factory=dict,
        description="Outputs: name to formula over inputs and other outputs.",
    )


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys instead of silently keeping the last."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False):
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ModelError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,  # type: ignore[arg-type]
)


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(
            str(p) for p in err["loc"] if not str(p).startswith(("constrained-", "function-"))
        )
        lines.append(f"  {loc or '(root)'}: {err['msg']}")
    return "invalid model:\n" + "\n".join(lines)


def _short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _check_input_values(inputs: Any) -> None:
    """Reject inputs that are neither a number nor a distribution dict with one short message.

    Run before pydantic so a bad input does not produce one error line per union branch.
    """
    if not isinstance(inputs, Mapping):
        return  # pydantic reports the wrong type of the whole section
    allowed = "a number (constant) or a distribution dict such as {type: normal, mean: 0, std: 1}"
    for name, value in inputs.items():
        given = f"{_short_repr(value)} ({type(value).__name__})"
        if isinstance(value, bool) or not isinstance(value, int | float | Mapping):
            raise ModelError(f"input {name!r}: got {given}; expected {allowed}")
        if isinstance(value, Mapping):
            kind = value.get("type")
            if isinstance(kind, str) and (kind in distribution_types() or kind == FIT_TYPE):
                continue
            if "type" in value and not isinstance(kind, str):
                reason = f"distribution 'type' must be a string, got {_short_repr(kind)}"
            else:
                try:
                    from_dict({"type": kind} if "type" in value else {})
                except ValueError as exc:
                    reason = str(exc)
                else:  # pragma: no cover - from_dict accepts only known types
                    reason = f"unknown distribution type {kind!r}"
            raise ModelError(f"input {name!r}: got {given}; {reason}")


def _check_name(kind: str, name: Any) -> None:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ModelError(f"{kind} name {name!r} is not a valid identifier")
    if name in FUNCTIONS:
        raise ModelError(f"{kind} name {name!r} is reserved for a function")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _CallableOutput:
    def __init__(self, name: str, function: Callable[..., Any]) -> None:
        if not callable(function):
            raise ModelError(f"output {name!r}: function must be callable")
        try:
            sig = inspect.signature(function)
        except (TypeError, ValueError) as exc:
            raise ModelError(f"output {name!r}: cannot inspect function signature") from exc
        self.function = function
        self.params: list[str] = []
        self.var_keyword = False
        for p in sig.parameters.values():
            if p.kind is p.VAR_KEYWORD:
                self.var_keyword = True
            elif p.kind is p.VAR_POSITIONAL:
                continue
            elif p.kind is p.POSITIONAL_ONLY:
                raise ModelError(
                    f"output {name!r}: function parameters must accept keywords, "
                    f"{p.name!r} is positional only"
                )
            else:
                self.params.append(p.name)


class Model:
    """A validated model: data sources, inputs and outputs.

    Build with :meth:`from_yaml` or :meth:`from_dict`. Relative data paths resolve against
    ``base_dir`` (the model file's folder for :meth:`from_yaml`).
    """

    def __init__(self, spec: ModelSpec, base_dir: str | PathLike[str] | None = None) -> None:
        self.spec = spec
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        self._tables: dict[str, pd.DataFrame] = {}
        self._callables: dict[str, _CallableOutput] = {}
        self._expressions: dict[str, Expression] = {}
        self._distributions: dict[str, Distribution] = {}
        self._correlation: Correlation | None = None
        self._fits: dict[str, FitResult] = {}
        self._validate()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], base_dir: str | PathLike[str] | None = None) -> Model:
        if not isinstance(d, Mapping):
            raise ModelError(f"model must be a mapping, got {type(d).__name__}")
        _check_input_values(d.get("inputs"))
        try:
            spec = ModelSpec.model_validate(dict(d))
        except ValidationError as exc:
            raise ModelError(_format_validation_error(exc)) from None
        return cls(spec, base_dir=base_dir)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> Model:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ModelError(f"model file not found: {p}") from None
        try:
            d = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader subclass
        except yaml.YAMLError as exc:
            raise ModelError(f"invalid YAML in {p}: {exc}") from None
        if not isinstance(d, dict):
            raise ModelError(f"model file {p} must contain a mapping at the top level")
        return cls.from_dict(d, base_dir=p.parent)

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The model in file form. Python callable outputs are not included."""
        return self.spec.model_dump(mode="json", exclude_unset=True)

    def to_yaml(self, path: str | PathLike[str] | None = None) -> str:
        """Write the model as YAML (to ``path`` if given) and return the text.

        Raises :class:`ModelError` if the model has Python callable outputs.
        """
        if self._callables:
            names = ", ".join(map(repr, self._callables))
            raise ModelError(
                f"output(s) {names} are Python callables and cannot be written to YAML"
            )
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """JSON Schema of the model file format."""
        return ModelSpec.model_json_schema()

    # -- accessors ----------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self.spec.inputs)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.spec.outputs) + tuple(self._callables)

    def constants(self) -> dict[str, float]:
        """Inputs given as plain numbers."""
        return {k: v for k, v in self.spec.inputs.items() if not isinstance(v, DistributionSpec)}

    def distributions(self) -> dict[str, Distribution]:
        """Uncertain inputs as distributions, in file order, ready for ``sample``."""
        return dict(self._distributions)

    def fits(self) -> dict[str, FitResult]:
        """The :class:`kerteriz.FitResult` of every ``fit`` input, by input name."""
        return dict(self._fits)

    def correlation(self) -> Correlation | None:
        """The rank correlation between inputs, ready for ``sample(..., correlation=...)``,
        or ``None`` when the model has no ``correlations`` section."""
        return self._correlation

    # -- validation ---------------------------------------------------------

    def _table(self, source: str) -> pd.DataFrame:
        if source not in self._tables:
            path = self._data_path(source)
            self._tables[source] = load_table(path)
        return self._tables[source]

    def _data_path(self, source: str) -> Path:
        p = Path(self.spec.data[source].path)
        return p if p.is_absolute() else self.base_dir / p

    def _column(self, name: str, source: Any, column: Any) -> np.ndarray:
        if not isinstance(source, str) or not isinstance(column, str):
            raise ModelError(f"input {name!r}: 'data' and 'column' must be names")
        if source not in self.spec.data:
            known = ", ".join(self.spec.data) or "(none)"
            raise ModelError(
                f"input {name!r}: data source {source!r} is not defined; defined sources: {known}"
            )
        try:
            return table_column(self._table(source), column, self._data_path(source))
        except DataSourceError as exc:
            raise ModelError(f"input {name!r}: {exc}") from None

    def _build_fit(self, name: str, d: dict[str, Any]) -> Distribution:
        allowed = {"type", "data", "column", "candidates", "criterion"}
        extra = [k for k in d if k not in allowed]
        if extra:
            raise ModelError(
                f"input {name!r}: unknown key(s) for fit: {', '.join(extra)}; "
                "allowed: data, column, candidates, criterion"
            )
        if "data" not in d or "column" not in d:
            raise ModelError(f"input {name!r}: fit needs both 'data' and 'column'")
        candidates = d.get("candidates")
        if candidates is not None and (
            not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates)
        ):
            raise ModelError(f"input {name!r}: 'candidates' must be a list of family names")
        criterion = d.get("criterion", "aic")
        values = self._column(name, d["data"], d["column"])
        try:
            result = fit(values, candidates=candidates, criterion=criterion)
        except ValueError as exc:
            raise ModelError(f"input {name!r}: column {d['column']!r}: {exc}") from None
        self._fits[name] = result
        return result.best

    def _build_distribution(self, name: str, spec: DistributionSpec) -> Distribution:
        d = spec.model_dump(mode="json")
        if d["type"] == FIT_TYPE:
            return self._build_fit(name, d)
        if d["type"] == "empirical" and ("data" in d or "column" in d):
            source = d.pop("data", None)
            column = d.pop("column", None)
            if source is None or column is None:
                raise ModelError(f"input {name!r}: empirical data needs both 'data' and 'column'")
            if "values" in d:
                raise ModelError(
                    f"input {name!r}: give either 'values' or 'data' and 'column', not both"
                )
            if len(d) > 1:
                extra = ", ".join(k for k in d if k != "type")
                raise ModelError(f"input {name!r}: unknown key(s) for empirical: {extra}")
            if source not in self.spec.data:
                known = ", ".join(self.spec.data) or "(none)"
                raise ModelError(
                    f"input {name!r}: data source {source!r} is not defined; "
                    f"defined sources: {known}"
                )
            try:
                values = table_column(self._table(source), column, self._data_path(source))
                return Empirical(values)
            except DataSourceError as exc:
                raise ModelError(f"input {name!r}: {exc}") from None
            except ValueError as exc:
                raise ModelError(f"input {name!r}: column {column!r}: {exc}") from None
        try:
            return from_dict(d)
        except ValueError as exc:
            raise ModelError(f"input {name!r}: {exc}") from None

    def _validate(self) -> None:
        spec = self.spec
        for name in spec.inputs:
            _check_name("input", name)
        for name in spec.outputs:
            _check_name("output", name)
        clash = [n for n in spec.outputs if n in spec.inputs]
        if clash:
            raise ModelError(
                f"name(s) {', '.join(map(repr, clash))} used for both an input and an output"
            )

        for name, value in spec.inputs.items():
            if isinstance(value, DistributionSpec):
                self._distributions[name] = self._build_distribution(name, value)
            elif not np.isfinite(value):
                raise ModelError(f"input {name!r}: constant must be finite, got {value}")

        self._correlation = self._build_correlation()

        for name, text in spec.outputs.items():
            try:
                self._expressions[name] = parse(text)
            except ValueError as exc:
                raise ModelError(f"output {name!r}: {exc}") from None

        known = set(spec.inputs) | set(spec.outputs)
        for name, expr in self._expressions.items():
            unknown = [n for n in expr.names if n not in known]
            if unknown:
                raise ModelError(
                    f"output {name!r} uses undefined name(s) {', '.join(map(repr, unknown))}"
                )
        self._order = self._dependency_order()

    def _build_correlation(self) -> Correlation | None:
        c = self.spec.correlations
        if c is None:
            return None
        for pair in c.pairs:
            a, b = pair.between
            for name in (a, b):
                if name not in self.spec.inputs:
                    raise ModelError(f"correlations: pair {a}-{b}: {name!r} is not an input")
                if name not in self._distributions:
                    raise ModelError(
                        f"correlations: pair {a}-{b}: input {name!r} is a constant and "
                        "cannot be correlated"
                    )
        used = {name for pair in c.pairs for name in pair.between}
        names = [n for n in self._distributions if n in used]
        pairs = [(p.between[0], p.between[1], p.value) for p in c.pairs]
        try:
            return Correlation.from_pairs(names, pairs, c.method, c.df, c.adjust)
        except ValueError as exc:
            raise ModelError(f"correlations: {exc}") from None

    def _dependencies(self) -> dict[str, list[str]]:
        outputs = set(self.output_names)
        deps: dict[str, list[str]] = {}
        for name, expr in self._expressions.items():
            deps[name] = [n for n in expr.names if n in outputs]
        for name, co in self._callables.items():
            deps[name] = [n for n in co.params if n in outputs]
        return deps

    def _dependency_order(self) -> list[str]:
        try:
            return list(TopologicalSorter(self._dependencies()).static_order())
        except CycleError as exc:
            cycle = exc.args[1]
            raise ModelError(
                f"circular reference between outputs: {' -> '.join(reversed(cycle))}"
            ) from None

    # -- Python callable outputs -------------------------------------------

    def add_output(self, name: str, function: Callable[..., Any]) -> Model:
        """Add an output computed by a Python function.

        The function's parameter names say which inputs and outputs it receives, as keyword
        arrays. A function with ``**kwargs`` also receives every input. Such outputs cannot be
        written to YAML.
        """
        _check_name("output", name)
        if name in self.spec.inputs or name in self.output_names:
            raise ModelError(f"name {name!r} is already used by an input or output")
        co = _CallableOutput(name, function)
        known = set(self.spec.inputs) | set(self.output_names)
        unknown = [p for p in co.params if p not in known and p != name]
        if name in co.params:
            raise ModelError(f"circular reference between outputs: {name} -> {name}")
        if unknown:
            raise ModelError(
                f"output {name!r}: function parameter(s) {', '.join(map(repr, unknown))} "
                "do not name an input or output"
            )
        self._callables[name] = co
        self._order = self._dependency_order()
        return self

    # -- evaluation ---------------------------------------------------------

    def evaluate(self, samples: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Evaluate every output for the given input arrays.

        ``samples`` maps each distribution input to a 1D array (for example the result of
        ``sample(model.distributions(), n)``). Constants are added automatically. Returns a
        dict of output name to 1D array, in declaration order.
        """
        missing = [n for n in self._distributions if n not in samples]
        if missing:
            raise ModelError(f"missing samples for input(s) {', '.join(map(repr, missing))}")
        extra = [n for n in samples if n not in self._distributions]
        if extra:
            raise ModelError(
                f"samples given for unknown or constant name(s) {', '.join(map(repr, extra))}"
            )
        arrays = {n: np.asarray(samples[n]) for n in self._distributions}
        lengths = {a.shape for a in arrays.values()}
        if any(len(s) != 1 for s in lengths) or len({s[0] for s in lengths}) > 1:
            raise ModelError("all sample arrays must be 1D and of equal length")
        n = next(iter(lengths))[0] if lengths else 1

        env: dict[str, Any] = dict(arrays)
        env.update(self.constants())
        inputs = dict(env)
        for name in self._order:
            if name in self._expressions:
                value = self._expressions[name].evaluate(env)
            else:
                co = self._callables[name]
                kwargs = dict(inputs) if co.var_keyword else {}
                kwargs.update({p: env[p] for p in co.params if p in env})
                value = np.asarray(co.function(**kwargs))
            try:
                env[name] = np.broadcast_to(value, (n,)).copy()
            except ValueError:
                raise ModelError(
                    f"output {name!r} has shape {np.shape(value)}, expected ({n},)"
                ) from None
        return {name: env[name] for name in self.output_names}

    def __repr__(self) -> str:
        return (
            f"Model(name={self.name!r}, inputs={list(self.input_names)}, "
            f"outputs={list(self.output_names)})"
        )


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the model JSON Schema to ``path``."""
    text = json.dumps(Model.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
