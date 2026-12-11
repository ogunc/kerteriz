"""Project schedules: tasks with uncertain durations, links between them, risk events and costs.

Example file::

    name: small_build
    start: 2027-01-04                 # optional
    calendar:                          # optional, default Monday to Friday, no holidays
      working_days: [mon, tue, wed, thu, fri]
      holidays: [2027-01-01]
    parameters:
      day_rate: 1200
    tasks:
      design:
        label: Design and drawings       # optional free text, such as the original task name
        duration: {type: pert, low: 8, mode: 10, high: 15}
        planned: 10
        cost: {fixed: 5000, per_day: day_rate}
      permits:
        duration: 20
        after: [design]
      foundation:
        duration: {type: triangular, low: 12, mode: 15, high: 25}
        after: [{task: permits, type: FS, lag: 2}]
      handover:
        duration: 0                    # milestone
        after: [foundation]
    risks:
      - name: heavy_rain
        probability: 0.3
        delay: {type: uniform, low: 2, high: 6}
        cost: 4000
        affects: [foundation]
    correlations:
      pairs:
        - {between: [design, foundation], value: 0.4}

Durations and lags are in working days. A duration is a number, a distribution dict or an
expression over the parameters; ``planned`` is the baseline duration (default: the mean). An
``after`` entry is a task name (finish to start, no lag) or a dict with ``task``, ``type``
(``FS``, ``SS``, ``FF`` or ``SF``) and ``lag``. A risk occurs with its probability; its delay is
then added to every task in ``affects`` and its cost to the project cost. A task costs
``fixed + per_day * duration``.

:meth:`Schedule.critical_path` computes the baseline critical path, :meth:`Schedule.simulate`
the distribution of the finish and the cost, and :meth:`Schedule.date_at` maps working day
offsets to calendar dates. :meth:`Schedule.with_uncertainty` turns fixed durations into three
point estimates.
"""

from __future__ import annotations

import datetime as dt
import keyword
import math
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
)

from kerteriz.correlation import Correlation
from kerteriz.distributions import Bernoulli, Distribution, distribution_types, from_dict
from kerteriz.expressions import FUNCTIONS, Expression, parse
from kerteriz.model import CorrelationsSpec, ModelError, _UniqueKeyLoader
from kerteriz.sampling import METHODS, sample
from kerteriz.simulation import Result, _check_seed, _version

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = [
    "LINK_TYPES",
    "CalendarSpec",
    "CostSpec",
    "CriticalPath",
    "LinkSpec",
    "RiskSpec",
    "Schedule",
    "ScheduleError",
    "ScheduleSimulation",
    "ScheduleSpec",
    "TaskSpec",
]

LINK_TYPES = ("FS", "SS", "FF", "SF")
DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
RESERVED = ("duration", "cost")  # the project columns of a simulation
CRITICAL_TOLERANCE = 1e-9  # relative to the project duration: total float this small is zero
OFFSET_TOLERANCE = 1e-9  # working day offsets within this of a whole number count as whole
DEFAULT_PERCENTILES = (10, 50, 80, 90)


class ScheduleError(ValueError):
    """A schedule file or definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------

Number = StrictInt | StrictFloat
DistributionType = Literal[distribution_types()]  # type: ignore[valid-type]


def _to_date(value: Any) -> Any:
    """Accept a date or an ISO ``YYYY-MM-DD`` string; reject datetimes and numbers."""
    if isinstance(value, dt.datetime):
        raise ValueError(f"expected a date such as 2027-01-04, got the date and time {value}")
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"invalid date {value!r}; write it as YYYY-MM-DD") from None
    raise ValueError(f"expected a date such as 2027-01-04, got {value!r}")


Date = Annotated[dt.date, BeforeValidator(_to_date)]


class DistributionSpec(BaseModel):
    """A distribution: ``type`` plus that distribution's parameters, as for a model input."""

    model_config = ConfigDict(extra="allow")

    type: DistributionType = Field(description="Distribution type.")  # type: ignore[valid-type]


Quantity = Number | str | DistributionSpec
Uncertain = Number | DistributionSpec


class LinkSpec(BaseModel):
    """A link from a predecessor: its type and lag."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(description="The predecessor.", min_length=1)
    type: Literal["FS", "SS", "FF", "SF"] = Field(
        default="FS",
        description="FS (finish to start), SS (start to start), FF (finish to finish) or SF "
        "(start to finish).",
    )
    lag: Number = Field(default=0, description="Lag in working days; may be negative.")


class CostSpec(BaseModel):
    """Task cost: ``fixed + per_day * duration``."""

    model_config = ConfigDict(extra="forbid")

    fixed: Quantity = Field(
        default=0, description="A number, a distribution or an expression over the parameters."
    )
    per_day: Quantity = Field(
        default=0,
        description="Cost per working day of the simulated duration: a number, a distribution "
        "or an expression over the parameters.",
    )


class TaskSpec(BaseModel):
    """A task."""

    model_config = ConfigDict(extra="forbid")

    description: str | None = Field(default=None, description="Free text description.")
    label: str | None = Field(
        default=None,
        description="Free text label, such as the task's name in the plan it was imported "
        "from; shown in the task tables.",
    )
    duration: Quantity = Field(
        description="Duration in working days: a number (0 for a milestone), a distribution "
        "or an expression over the parameters."
    )
    planned: Number | None = Field(
        default=None,
        description="Baseline duration in working days. Default: the mean of the duration.",
    )
    after: list[str | LinkSpec] = Field(
        default_factory=list,
        description="Predecessors: a task name (finish to start, no lag) or a link dict.",
    )
    cost: CostSpec | None = Field(default=None, description="Task cost.")


class RiskSpec(BaseModel):
    """A risk event: with its probability it delays the affected tasks and adds a cost."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Risk name, unique.", min_length=1)
    description: str | None = Field(default=None, description="Free text description.")
    probability: Number = Field(
        description="Probability that the risk occurs, from 0 to 1.",
        json_schema_extra={"minimum": 0, "maximum": 1},
    )
    delay: Uncertain = Field(
        default=0,
        description="Working days added to every affected task when the risk occurs: a "
        "number or a distribution.",
    )
    cost: Uncertain = Field(
        default=0,
        description="Cost added to the project when the risk occurs: a number or a distribution.",
    )
    affects: list[str] = Field(default_factory=list, description="Tasks the delay applies to.")


class CalendarSpec(BaseModel):
    """Working days and holidays."""

    model_config = ConfigDict(extra="forbid")

    working_days: list[str] = Field(
        default_factory=lambda: list(DAY_NAMES[:5]),
        description="Working days of the week: mon, tue, wed, thu, fri, sat, sun.",
        min_length=1,
    )
    holidays: list[Date] = Field(default_factory=list, description="Non working dates.")


class ScheduleSpec(BaseModel):
    """The schedule file format."""

    model_config = ConfigDict(
        extra="forbid",
        title="kerteriz schedule",
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    name: str = Field(description="Schedule name.", min_length=1)
    description: str = Field(default="", description="Free text description.")
    start: Date | None = Field(
        default=None, description="Project start date, the first working day on or after it."
    )
    calendar: CalendarSpec | None = Field(
        default=None, description="Working days and holidays. Default: Monday to Friday."
    )
    parameters: dict[str, Number | DistributionSpec] = Field(
        default_factory=dict,
        description="Named numbers or distributions used in duration and cost expressions.",
    )
    tasks: dict[str, TaskSpec] = Field(description="Tasks by name.", min_length=1)
    risks: list[RiskSpec] = Field(default_factory=list, description="Risk events.")
    correlations: CorrelationsSpec | None = Field(
        default=None, description="Rank correlations between task durations."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(
            str(p)
            for p in err["loc"]
            if not str(p).startswith(("constrained-", "function-"))
            and str(p) not in ("str", "LinkSpec", "int", "float", "DistributionSpec")
        )
        lines.append(f"  {loc or '(root)'}: {err['msg']}")
    return "invalid schedule:\n" + "\n".join(dict.fromkeys(lines))


def _check_links(tasks: Any) -> None:
    """Clear messages for ``after`` entries before pydantic, which would report one line per
    branch of the union."""
    if not isinstance(tasks, Mapping):
        return
    for name, task in tasks.items():
        if not isinstance(task, Mapping) or not isinstance(task.get("after"), list):
            continue
        for entry in task["after"]:
            if isinstance(entry, str):
                continue
            if not isinstance(entry, Mapping):
                raise ScheduleError(
                    f"task {name!r}: 'after' entry {entry!r} must be a task name or a dict "
                    "with task, type and lag"
                )
            extra = [k for k in entry if k not in ("task", "type", "lag")]
            if extra:
                raise ScheduleError(
                    f"task {name!r}: unknown key(s) {', '.join(map(repr, extra))} in a link; "
                    "allowed: task, type, lag"
                )
            if not isinstance(entry.get("task"), str):
                raise ScheduleError(f"task {name!r}: a link needs 'task', the predecessor name")
            kind = entry.get("type", "FS")
            if kind not in LINK_TYPES:
                raise ScheduleError(
                    f"task {name!r}: unknown link type {kind!r} after {entry['task']!r}; "
                    "use FS, SS, FF or SF"
                )
            lag = entry.get("lag", 0)
            if isinstance(lag, bool) or not isinstance(lag, int | float) or not math.isfinite(lag):
                raise ScheduleError(
                    f"task {name!r}: lag after {entry['task']!r} must be a number, got {lag!r}"
                )


def _check_name(kind: str, name: Any) -> None:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ScheduleError(f"{kind} name {name!r} is not a valid identifier")
    if name in FUNCTIONS:
        raise ScheduleError(f"{kind} name {name!r} is reserved for a function")
    if name in RESERVED:
        raise ScheduleError(
            f"{kind} name {name!r} is reserved for the project {name} in simulation results"
        )


class _Link:
    """A validated link ``pred -> task``: indexes, type and lag."""

    __slots__ = ("pred", "task", "type", "lag")

    def __init__(self, pred: int, task: int, kind: str, lag: float) -> None:
        self.pred = pred
        self.task = task
        self.type = kind
        self.lag = lag


class _Value:
    """A number, a distribution or an expression over the parameters, with its base value."""

    def __init__(
        self,
        constant: float | None = None,
        distribution: Distribution | None = None,
        expression: Expression | None = None,
    ) -> None:
        self.constant = constant
        self.distribution = distribution
        self.expression = expression

    @property
    def is_constant(self) -> bool:
        return self.constant is not None


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


class Schedule:
    """A validated project schedule. Build with :meth:`from_yaml` or :meth:`from_dict`."""

    def __init__(self, spec: ScheduleSpec) -> None:
        self.spec = spec
        self._validate()

    # -- construction and serialization -------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Schedule:
        if not isinstance(d, Mapping):
            raise ScheduleError(f"schedule must be a mapping, got {type(d).__name__}")
        _check_links(d.get("tasks"))
        try:
            spec = ScheduleSpec.model_validate(dict(d))
        except ValidationError as exc:
            raise ScheduleError(_format_validation_error(exc)) from None
        return cls(spec)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> Schedule:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ScheduleError(f"schedule file not found: {p}") from None
        try:
            d = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader subclass
        except ModelError as exc:
            raise ScheduleError(f"invalid YAML in {p}: {exc}") from None
        except yaml.YAMLError as exc:
            raise ScheduleError(f"invalid YAML in {p}: {exc}") from None
        except ValueError as exc:  # an impossible date such as 2027-02-30
            raise ScheduleError(f"invalid date in {p}: {exc}") from None
        if not isinstance(d, dict):
            raise ScheduleError(f"schedule file {p} must contain a mapping at the top level")
        return cls.from_dict(d)

    def to_dict(self) -> dict[str, Any]:
        """The schedule in file form; dates are ``datetime.date`` objects."""
        return self.spec.model_dump(mode="python", exclude_unset=True)

    def to_yaml(self, path: str | PathLike[str] | None = None) -> str:
        """Write the schedule as YAML (to ``path`` if given) and return the text."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """JSON Schema of the schedule file format."""
        return ScheduleSpec.model_json_schema()

    # -- accessors ------------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def start(self) -> dt.date | None:
        return self.spec.start

    @property
    def task_names(self) -> tuple[str, ...]:
        return tuple(self.spec.tasks)

    @property
    def risk_names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.spec.risks)

    def correlation(self) -> Correlation | None:
        """The rank correlation between task durations, or ``None``."""
        return self._correlation

    def labels(self) -> dict[str, str] | None:
        """Task name to label (``""`` for a task without one), or ``None`` when no task has a
        label."""
        if all(task.label is None for task in self.spec.tasks.values()):
            return None
        return {name: task.label or "" for name, task in self.spec.tasks.items()}

    def with_uncertainty(
        self,
        low: float = 0.9,
        mode: float = 1.0,
        high: float = 1.3,
        type: str = "pert",
        tasks: Any = None,
    ) -> Schedule:
        """A new schedule in which every selected task with a fixed, non zero duration gets a
        three point distribution at ``low``, ``mode`` and ``high`` times that duration, and
        ``planned`` set to the original duration so the baseline stays as it was.

        ``type`` is ``"pert"`` or ``"triangular"``. ``tasks`` limits the change to the named
        tasks (default: all). Milestones (duration 0), tasks whose duration is already a
        distribution or an expression, and tasks not selected are left as they are. This
        schedule is not changed.
        """
        if type not in ("pert", "triangular"):
            raise ScheduleError(f"type must be 'pert' or 'triangular', got {type!r}")
        factors = []
        for label, value in (("low", low), ("mode", mode), ("high", high)):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float | np.integer | np.floating)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ScheduleError(f"{label} must be a non-negative number, got {value!r}")
            factors.append(float(value))
        if not factors[0] <= factors[1] <= factors[2] or factors[0] == factors[2]:
            raise ScheduleError(
                f"the multiples must satisfy low <= mode <= high and low < high, got low={low}, "
                f"mode={mode}, high={high}"
            )
        if tasks is None:
            selected = set(self.spec.tasks)
        else:
            if isinstance(tasks, str):
                tasks = [tasks]
            selected = set()
            for name in tasks:
                if name not in self._index:
                    raise ScheduleError(
                        f"with_uncertainty: {name!r} is not a task; tasks: "
                        f"{', '.join(self.spec.tasks)}"
                    )
                selected.add(name)
        d = self.to_dict()
        for name, task in d["tasks"].items():
            value = self._durations[self._index[name]]
            if name not in selected or not value.is_constant or value.constant == 0:
                continue
            base = float(value.constant)  # type: ignore[arg-type]
            lo, mo, hi = (float(f"{f * base:.12g}") for f in factors)
            task["duration"] = {"type": type, "low": lo, "mode": mo, "high": hi}
            task["planned"] = int(base) if base.is_integer() else base
        return Schedule.from_dict(d)

    def baseline_durations(self) -> dict[str, float]:
        """Baseline duration of every task: ``planned``, else the duration's mean (an
        expression is evaluated with every uncertain parameter at its mean)."""
        return dict(self._baseline)

    # -- validation -------------------------------------------------------------

    def _validate(self) -> None:
        spec = self.spec
        seen: dict[str, str] = {}
        for kind, names in (
            ("parameter", list(spec.parameters)),
            ("task", list(spec.tasks)),
            ("risk", [r.name for r in spec.risks]),
        ):
            for name in names:
                _check_name(kind, name)
                if name in seen:
                    raise ScheduleError(
                        f"name {name!r} is used for both a {seen[name]} and a {kind}"
                        if seen[name] != kind
                        else f"{kind} name {name!r} is used more than once"
                    )
                seen[name] = kind

        # calendar
        calendar = spec.calendar or CalendarSpec()
        for day in calendar.working_days:
            if day not in DAY_NAMES:
                raise ScheduleError(
                    f"calendar: invalid day name {day!r}; use {', '.join(DAY_NAMES)}"
                )
        repeated = [
            d for i, d in enumerate(calendar.working_days) if d in calendar.working_days[:i]
        ]
        if repeated:
            raise ScheduleError(f"calendar: day {repeated[0]!r} is listed more than once")
        self._weekmask = [d in calendar.working_days for d in DAY_NAMES]
        self._holidays = sorted(set(calendar.holidays))

        # parameters
        self._parameters: dict[str, _Value] = {}
        for name, value in spec.parameters.items():
            self._parameters[name] = self._value(f"parameter {name!r}", value, expressions=False)

        # tasks
        index = {name: i for i, name in enumerate(spec.tasks)}
        self._index = index
        self._durations: list[_Value] = []
        self._costs: list[tuple[_Value, _Value] | None] = []
        self._links: list[_Link] = []
        for name, task in spec.tasks.items():
            where = f"task {name!r}"
            value = self._value(f"{where}: duration", task.duration)
            if value.is_constant and value.constant < 0:  # type: ignore[operator]
                raise ScheduleError(f"{where}: duration must not be negative, got {value.constant}")
            self._durations.append(value)
            if task.planned is not None and (not math.isfinite(task.planned) or task.planned < 0):
                raise ScheduleError(
                    f"{where}: planned must be a non-negative number, got {task.planned}"
                )
            if task.cost is None:
                self._costs.append(None)
            else:
                self._costs.append(
                    (
                        self._value(f"{where}: cost fixed", task.cost.fixed),
                        self._value(f"{where}: cost per_day", task.cost.per_day),
                    )
                )
            for entry in task.after:
                link = entry if isinstance(entry, LinkSpec) else LinkSpec(task=entry)
                if link.task == name:
                    raise ScheduleError(f"{where} is linked to itself")
                if link.task not in index:
                    raise ScheduleError(
                        f"{where}: unknown predecessor {link.task!r}; tasks: "
                        f"{', '.join(spec.tasks)}"
                    )
                if not math.isfinite(link.lag):
                    raise ScheduleError(f"{where}: lag after {link.task!r} must be finite")
                self._links.append(_Link(index[link.task], index[name], link.type, float(link.lag)))
        self._order = self._topological_order()

        # risks
        self._risks: list[tuple[_Value, _Value, list[int]]] = []
        for risk in spec.risks:
            where = f"risk {risk.name!r}"
            p = risk.probability
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ScheduleError(f"{where}: probability must be between 0 and 1, got {p}")
            affected = []
            for task_name in risk.affects:
                if task_name not in index:
                    raise ScheduleError(
                        f"{where}: affects unknown task {task_name!r}; tasks: "
                        f"{', '.join(spec.tasks)}"
                    )
                affected.append(index[task_name])
            delay = self._value(f"{where}: delay", risk.delay, expressions=False)
            cost = self._value(f"{where}: cost", risk.cost, expressions=False)
            self._risks.append((delay, cost, affected))

        self._correlation = self._build_correlation()
        self._baseline = self._compute_baseline()

    def _value(self, where: str, raw: Any, expressions: bool = True) -> _Value:
        if isinstance(raw, DistributionSpec):
            try:
                return _Value(distribution=from_dict(raw.model_dump(mode="json")))
            except ValueError as exc:
                raise ScheduleError(f"{where}: {exc}") from None
        if isinstance(raw, str):
            if not expressions:  # pragma: no cover - the schema allows no strings here
                raise ScheduleError(f"{where}: must be a number or a distribution")
            try:
                expr = parse(raw)
            except ValueError as exc:
                raise ScheduleError(f"{where}: {exc}") from None
            unknown = [n for n in expr.names if n not in self.spec.parameters]
            if unknown:
                known = ", ".join(self.spec.parameters) or "(none)"
                raise ScheduleError(
                    f"{where} uses undefined name(s) {', '.join(map(repr, unknown))}; "
                    f"parameters: {known}"
                )
            return _Value(expression=expr)
        value = float(raw)
        if not math.isfinite(value):
            raise ScheduleError(f"{where}: must be finite, got {raw}")
        return _Value(constant=value)

    def _topological_order(self) -> list[int]:
        """Task indexes with every predecessor before its successors; ties keep file order.
        Raises for a cycle, listing its tasks."""
        k = len(self.spec.tasks)
        successors: list[list[int]] = [[] for _ in range(k)]
        indegree = [0] * k
        for link in self._links:
            successors[link.pred].append(link.task)
            indegree[link.task] += 1
        ready = [i for i in range(k) if indegree[i] == 0]
        order: list[int] = []
        while ready:
            ready.sort()
            i = ready.pop(0)
            order.append(i)
            for j in successors[i]:
                indegree[j] -= 1
                if indegree[j] == 0:
                    ready.append(j)
        if len(order) < k:
            names = list(self.spec.tasks)
            cycle = _find_cycle(successors, {i for i in range(k) if indegree[i] > 0})
            raise ScheduleError(
                "circular links between tasks: " + " -> ".join(names[i] for i in cycle)
            )
        return order

    def _build_correlation(self) -> Correlation | None:
        c = self.spec.correlations
        if c is None:
            return None
        for pair in c.pairs:
            a, b = pair.between
            for name in (a, b):
                if name not in self._index:
                    raise ScheduleError(f"correlations: pair {a}-{b}: {name!r} is not a task")
                if self._durations[self._index[name]].distribution is None:
                    raise ScheduleError(
                        f"correlations: pair {a}-{b}: task {name!r} has no duration "
                        "distribution to correlate (its duration is fixed or an expression)"
                    )
        used = {name for pair in c.pairs for name in pair.between}
        names = [n for n in self.spec.tasks if n in used]
        pairs = [(p.between[0], p.between[1], p.value) for p in c.pairs]
        try:
            return Correlation.from_pairs(names, pairs, c.method, c.df, c.adjust)
        except ValueError as exc:
            raise ScheduleError(f"correlations: {exc}") from None

    def _base_parameters(self) -> dict[str, float]:
        out = {}
        for name, value in self._parameters.items():
            if value.distribution is not None:
                mean = float(value.distribution.mean())
                if not math.isfinite(mean):
                    raise ScheduleError(f"parameter {name!r} has no finite mean ({mean})")
                out[name] = mean
            else:
                out[name] = float(value.constant)  # type: ignore[arg-type]
        return out

    def _base_value(self, where: str, value: _Value, params: Mapping[str, float]) -> float:
        if value.constant is not None:
            return value.constant
        if value.distribution is not None:
            result = float(value.distribution.mean())
        else:
            assert value.expression is not None
            result = float(np.asarray(value.expression.evaluate(params), dtype=float))
        if not math.isfinite(result):
            raise ScheduleError(f"{where} has no finite base value ({result})")
        return result

    def _compute_baseline(self) -> dict[str, float]:
        params = self._base_parameters()
        out = {}
        for (name, task), value in zip(self.spec.tasks.items(), self._durations, strict=True):
            if task.planned is not None:
                out[name] = float(task.planned)
                continue
            base = self._base_value(f"task {name!r}: duration", value, params)
            if base < 0:
                raise ScheduleError(f"task {name!r}: baseline duration is negative ({base})")
            out[name] = base
        return out

    # -- critical path ----------------------------------------------------------

    def critical_path(self, durations: Mapping[str, float] | None = None) -> CriticalPath:
        """Forward and backward pass with the baseline durations, or with ``durations`` (task
        name to working days) for the tasks it names. Risks are not applied."""
        values = self.baseline_durations()
        if durations is not None:
            if not isinstance(durations, Mapping):
                raise ScheduleError("durations must be a mapping of task name to working days")
            for name, value in durations.items():
                if name not in self._index:
                    raise ScheduleError(f"durations: {name!r} is not a task")
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float | np.integer | np.floating)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ScheduleError(
                        f"durations: task {name!r} needs a non-negative number, got {value!r}"
                    )
                values[name] = float(value)
        d = np.array([[values[name]] for name in self.spec.tasks], dtype=float)
        es, ef, ls, lf, total = self._passes(d)
        project = float(total[0])
        critical = _is_critical(ls - es, total)[:, 0]
        # rounding noise below the tolerance would show as -0.00: a critical task's late
        # times are its early times
        late_start = np.where(critical, es[:, 0], ls[:, 0])
        late_finish = np.where(critical, ef[:, 0], lf[:, 0])
        names = list(self.spec.tasks)
        table = pd.DataFrame(
            {
                "duration": d[:, 0],
                "early_start": es[:, 0],
                "early_finish": ef[:, 0],
                "late_start": late_start,
                "late_finish": late_finish,
                "total_float": late_start - es[:, 0] + 0.0,
                "critical": critical,
            },
            index=pd.Index(names, name="task"),
        )
        position = {i: rank for rank, i in enumerate(self._order)}
        path = sorted(
            (i for i in range(len(names)) if critical[i]),
            key=lambda i: (es[i, 0], ef[i, 0], position[i]),
        )
        params = self._base_parameters()
        cost = 0.0
        for i, name in enumerate(names):
            pair = self._costs[i]
            if pair is not None:
                fixed = self._base_value(f"task {name!r}: cost fixed", pair[0], params)
                per_day = self._base_value(f"task {name!r}: cost per_day", pair[1], params)
                cost += fixed + per_day * values[name]
        finish = self.date_at(project, finish=True) if self.start is not None else None
        return CriticalPath(table, project, [names[i] for i in path], cost, finish)

    def _passes(
        self, d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward and backward pass for durations ``d`` of shape (tasks, samples).

        Returns early start, early finish, late start, late finish (each (tasks, samples)) and
        the project duration (samples,). No task starts before 0 and none finishes after the
        project duration."""
        k, n = d.shape
        preds: list[list[_Link]] = [[] for _ in range(k)]
        succs: list[list[_Link]] = [[] for _ in range(k)]
        for link in self._links:
            preds[link.task].append(link)
            succs[link.pred].append(link)
        es = np.zeros((k, n))
        ef = np.zeros((k, n))
        for j in self._order:
            start = np.zeros(n)
            for link in preds[j]:
                i = link.pred
                if link.type == "FS":
                    bound = ef[i] + link.lag
                elif link.type == "SS":
                    bound = es[i] + link.lag
                elif link.type == "FF":
                    bound = ef[i] + link.lag - d[j]
                else:  # SF
                    bound = es[i] + link.lag - d[j]
                start = np.maximum(start, bound)
            es[j] = start
            ef[j] = start + d[j]
        total = ef.max(axis=0)
        ls = np.zeros((k, n))
        lf = np.zeros((k, n))
        for i in reversed(self._order):
            finish = total.copy()
            for link in succs[i]:
                j = link.task
                if link.type == "FS":
                    bound = ls[j] - link.lag
                elif link.type == "SS":
                    bound = ls[j] - link.lag + d[i]
                elif link.type == "FF":
                    bound = lf[j] - link.lag
                else:  # SF
                    bound = lf[j] - link.lag + d[i]
                finish = np.minimum(finish, bound)
            lf[i] = finish
            ls[i] = finish - d[i]
        return es, ef, ls, lf, total

    # -- simulation -----------------------------------------------------------------

    def simulate(
        self, n: int = 10_000, method: str = "lhs", seed: int | None = None
    ) -> ScheduleSimulation:
        """Sample durations, risks and costs, and run the critical path on every sample.

        Parameters
        ----------
        n, method, seed:
            Number of samples, ``"lhs"`` (default) or ``"mc"``, and a non-negative integer
            seed. ``None`` draws a seed; it is recorded in ``result.info["seed"]``. The same
            schedule, ``n``, ``method`` and ``seed`` give identical samples.

        Every uncertain quantity (parameters, durations, costs, risk occurrences, delays and
        risk costs) is sampled in one call, so Latin hypercube sampling covers each of them
        and the correlations between task durations apply. Risk delays are added to the
        affected durations; a negative duration in any sample raises ``ScheduleError``.
        """
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        seed = _check_seed(seed)
        n = int(n)
        names = list(self.spec.tasks)

        # every uncertain quantity, in a fixed order; task durations under their own names so
        # the correlation applies to them
        dists: dict[str, Distribution] = {}
        for name, value in self._parameters.items():
            if value.distribution is not None:
                dists[name] = value.distribution
        for name, value in zip(names, self._durations, strict=True):
            if value.distribution is not None:
                dists[name] = value.distribution
        for name, pair in zip(names, self._costs, strict=True):
            if pair is not None:
                for part, value in zip(("fixed", "per_day"), pair, strict=True):
                    if value.distribution is not None:
                        dists[f"{name}:cost:{part}"] = value.distribution
        for risk, (delay, cost, _) in zip(self.spec.risks, self._risks, strict=True):
            if 0 < risk.probability < 1:
                dists[f"{risk.name}:occurs"] = Bernoulli(float(risk.probability))
            if delay.distribution is not None:
                dists[f"{risk.name}:delay"] = delay.distribution
            if cost.distribution is not None:
                dists[f"{risk.name}:cost"] = cost.distribution
        draws = (
            sample(dists, n, method=method, seed=seed, correlation=self._correlation)
            if dists
            else {}
        )

        env: dict[str, Any] = {}
        for name, value in self._parameters.items():
            env[name] = draws[name] if value.distribution is not None else value.constant

        def values(key: str, value: _Value) -> np.ndarray:
            if value.distribution is not None:
                out = draws[key]
            elif value.expression is not None:
                out = value.expression.evaluate(env)
            else:
                out = value.constant
            return np.broadcast_to(np.asarray(out, dtype=float), (n,)).copy()

        durations = np.array(
            [values(name, value) for name, value in zip(names, self._durations, strict=True)]
        )
        occurs: dict[str, np.ndarray] = {}
        cost = np.zeros(n)
        for risk, (delay, risk_cost, affected) in zip(self.spec.risks, self._risks, strict=True):
            if 0 < risk.probability < 1:
                happened = draws[f"{risk.name}:occurs"].astype(np.int64)
            else:
                happened = np.full(n, int(risk.probability), dtype=np.int64)
            occurs[risk.name] = happened
            added = happened * values(f"{risk.name}:delay", delay)
            for i in affected:
                durations[i] += added
            cost += happened * values(f"{risk.name}:cost", risk_cost)
        for i, name in enumerate(names):
            bad = ~(durations[i] >= 0)
            if bad.any():
                raise ScheduleError(
                    f"task {name!r}: duration is negative or not a number in {int(bad.sum())} "
                    f"of {n} samples (smallest {np.nanmin(durations[i]):g}); use a "
                    "distribution that stays at or above 0, for example with 'lower: 0'"
                )
        for i, (name, pair) in enumerate(zip(names, self._costs, strict=True)):
            if pair is not None:
                fixed = values(f"{name}:cost:fixed", pair[0])
                per_day = values(f"{name}:cost:per_day", pair[1])
                cost += fixed + per_day * durations[i]

        es, ef, ls, lf, total = self._passes(durations)
        critical = _is_critical(ls - es, total)

        columns: dict[str, np.ndarray] = {}
        for name, value in self._parameters.items():
            if value.distribution is not None:
                columns[name] = draws[name]
        for i, name in enumerate(names):
            columns[name] = durations[i]
        columns.update(occurs)
        columns["duration"] = total
        columns["cost"] = cost
        samples = pd.DataFrame(columns, index=pd.RangeIndex(n))
        inputs = [c for c in columns if c not in RESERVED]
        info = {
            "model": self.name,
            "kind": "schedule",
            "n": n,
            "method": method,
            "seed": seed,
            "kerteriz_version": _version(),
            "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "inputs": inputs,
            "outputs": list(RESERVED),
            "constants": {
                name: value.constant
                for name, value in self._parameters.items()
                if value.constant is not None
            },
            "tasks": names,
            "risks": list(occurs),
            "start": self.start.isoformat() if self.start is not None else None,
            "correlation": (self._correlation.to_dict() if self._correlation is not None else None),
            "fits": {},
        }
        result = Result(samples, info, schedule=self)
        return ScheduleSimulation(self, result, durations, es, ef, critical)

    # -- calendar -----------------------------------------------------------------

    def date_at(self, working_day: float, finish: bool = False) -> dt.date:
        """Calendar date of a working day offset from the start.

        Offsets count working days from the beginning of the first working day on or after
        ``start``; non working days and holidays are skipped. A start at offset ``t`` falls on
        working day ``ceil(t)`` (counted from 0), so a fractional offset rounds up to the next
        working day. With ``finish=True`` the offset is the end of the work: the date is the
        last working day worked, working day ``ceil(t) - 1`` (the first for ``t = 0``).
        """
        value = np.asarray(working_day, dtype=float)
        if value.ndim != 0:
            raise ScheduleError("date_at takes a single offset; use dates_at for several")
        return self.dates_at(value[None], finish=finish)[0]

    def dates_at(self, working_days: Any, finish: bool = False) -> list[dt.date]:
        """:meth:`date_at` for several offsets."""
        if self.start is None:
            raise ScheduleError(
                f"schedule {self.name!r} has no start date; set 'start: YYYY-MM-DD' to get "
                "calendar dates"
            )
        offsets = np.asarray(working_days, dtype=float).ravel()
        if not np.all(np.isfinite(offsets)) or np.any(offsets < 0):
            raise ScheduleError("working day offsets must be finite and not negative")
        days = np.ceil(offsets - OFFSET_TOLERANCE)
        if finish:
            days = days - 1
        days = np.maximum(days, 0).astype(np.int64)
        dates = np.busday_offset(
            np.datetime64(self.start, "D"),
            days,
            roll="forward",
            weekmask=self._weekmask,
            holidays=np.array(self._holidays, dtype="datetime64[D]"),
        )
        return [d.item() for d in dates]

    def chart(self, title: str | None = None) -> Chart:
        """The baseline plan as a :class:`kerteriz.Chart`, without simulating: a bar per task
        from its early start to its early finish, critical tasks marked, the total float of
        the others and the milestones; see :func:`kerteriz.charts.plan_chart`."""
        from kerteriz.charts import plan_chart

        return plan_chart(self, title=title)

    def __repr__(self) -> str:
        return (
            f"Schedule(name={self.name!r}, tasks={len(self.spec.tasks)}, "
            f"risks={len(self.spec.risks)})"
        )


def _is_critical(total_float: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """Zero total float within the tolerance, relative to the project duration."""
    return np.abs(total_float) <= CRITICAL_TOLERANCE * np.maximum(1.0, np.abs(duration))


class CriticalPath:
    """The outcome of :meth:`Schedule.critical_path`.

    Attributes
    ----------
    table:
        DataFrame indexed by task, in file order: ``duration``, ``early_start``,
        ``early_finish``, ``late_start``, ``late_finish``, ``total_float`` and ``critical``
        (zero total float). Times are working day offsets from the start.
    duration:
        Project duration: the latest early finish.
    critical_tasks:
        The critical tasks ordered by early start.
    cost:
        Baseline cost: every task's ``fixed + per_day * duration`` with uncertain values at
        their means; risks are not included.
    finish_date:
        Calendar date of the finish, ``None`` without a start date.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        duration: float,
        critical_tasks: list[str],
        cost: float,
        finish_date: dt.date | None,
    ) -> None:
        self.table = table
        self.duration = duration
        self.critical_tasks = critical_tasks
        self.cost = cost
        self.finish_date = finish_date

    def __repr__(self) -> str:
        return (
            f"CriticalPath(duration={self.duration:g}, critical_tasks={self.critical_tasks}, "
            f"cost={self.cost:g})"
        )


class ScheduleSimulation:
    """The outcome of :meth:`Schedule.simulate`.

    Attributes
    ----------
    result:
        A :class:`kerteriz.Result`. Its samples hold the uncertain parameters, one column per
        task with its simulated duration (risk delays included), one 0/1 column per risk
        (1 when it occurred), and the outputs ``duration`` (project, working days) and
        ``cost`` (project total). ``summary``, ``probability``, ``sensitivity`` and
        ``tornado`` work on it.
    tasks:
        DataFrame indexed by task, sorted by ``cruciality``: ``mean_duration``,
        ``criticality`` (share of samples in which the task has zero total float),
        ``correlation`` (Pearson correlation of the task duration with the project duration;
        ``NaN`` for a duration that does not vary), ``cruciality`` (criticality times
        correlation), and the mean, P10, P50, P80 and P90 of the early start
        (``start_mean``, ``start_p10``, ...) and of the early finish (``finish_mean``, ...).
        When any task has a label, a first column ``label`` holds the labels.
    baseline:
        The :class:`CriticalPath` of the baseline durations.
    baseline_probability:
        Probability of finishing within the baseline duration.
    """

    def __init__(
        self,
        schedule: Schedule,
        result: Result,
        durations: np.ndarray,
        early_start: np.ndarray,
        early_finish: np.ndarray,
        critical: np.ndarray,
    ) -> None:
        self.schedule = schedule
        self.result = result
        self.early_start = early_start
        self.early_finish = early_finish
        self.baseline = schedule.critical_path()
        total = result.values("duration")
        tolerance = CRITICAL_TOLERANCE * max(1.0, self.baseline.duration)
        self.baseline_probability = float(np.mean(total <= self.baseline.duration + tolerance))

        rows = {}
        for i, name in enumerate(schedule.task_names):
            d = durations[i]
            varies = np.ptp(d) > 0 and np.ptp(total) > 0
            correlation = float(np.corrcoef(d, total)[0, 1]) if varies else math.nan
            criticality = float(np.mean(critical[i]))
            row = {
                "mean_duration": float(np.mean(d)),
                "criticality": criticality,
                "correlation": correlation,
                "cruciality": criticality * correlation,
            }
            for label, times in (("start", early_start[i]), ("finish", early_finish[i])):
                row[f"{label}_mean"] = float(np.mean(times))
                for q, v in zip(
                    DEFAULT_PERCENTILES, np.percentile(times, DEFAULT_PERCENTILES), strict=True
                ):
                    row[f"{label}_p{q}"] = float(v)
            rows[name] = row
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "task"
        labels = schedule.labels()
        if labels is not None:
            table.insert(0, "label", pd.Series(labels))
        self.tasks = table.sort_values(
            "cruciality", ascending=False, na_position="last", kind="stable"
        )

    def finish_date(self, percentile: float = 80) -> dt.date:
        """Calendar date by which the project finishes with the given probability (0 to
        100): the date of that percentile of the project duration. Needs a start date."""
        value = self.result.percentile("duration", percentile)
        return self.schedule.date_at(value, finish=True)

    def finish_dates(self, percentiles: Any = DEFAULT_PERCENTILES) -> pd.Series:
        """:meth:`finish_date` for several percentiles, as a Series indexed ``p10``, ...
        Needs a start date."""
        qs = [float(q) for q in percentiles]
        values = np.atleast_1d(self.result.percentile("duration", qs))
        dates = self.schedule.dates_at(values, finish=True)
        return pd.Series(dates, index=[f"p{q:g}" for q in qs], name="finish_date")

    def gantt(self, percentile: float = 80) -> pd.DataFrame:
        """Per task: baseline start and finish, and the given percentile of the simulated
        early start and early finish, as working day offsets and, with a start date, as dates
        (``..._date`` columns; a start is the first day worked, a finish the last, and both
        dates of a milestone are the day it completes).

        Each percentile is taken per task over the samples, so the percentile columns are
        not one consistent schedule. When any task has a label, a first column ``label``
        holds the labels. Data only; no plot."""
        q = float(percentile)
        if not 0 <= q <= 100:
            raise ValueError(f"percentile must be between 0 and 100, got {percentile!r}")
        label = f"p{q:g}"
        base = self.baseline.table
        table = pd.DataFrame(
            {
                "baseline_start": base["early_start"],
                "baseline_finish": base["early_finish"],
                f"{label}_start": np.percentile(self.early_start, q, axis=1),
                f"{label}_finish": np.percentile(self.early_finish, q, axis=1),
            },
            index=base.index,
        )
        if self.schedule.start is not None:
            for prefix in ("baseline", label):
                start = table[f"{prefix}_start"].to_numpy()
                finish = table[f"{prefix}_finish"].to_numpy()
                # a milestone marks a completion: both its dates are the last day worked
                milestone = finish <= start
                table[f"{prefix}_start_date"] = [
                    self.schedule.date_at(t, finish=bool(m))
                    for t, m in zip(start, milestone, strict=True)
                ]
                table[f"{prefix}_finish_date"] = self.schedule.dates_at(finish, finish=True)
        labels = self.schedule.labels()
        if labels is not None:
            table.insert(0, "label", pd.Series(labels))
        return table

    def chart(self, kind: str = "bars", percentile: float = 80, title: str | None = None) -> Chart:
        """A :class:`kerteriz.Chart`: ``"bars"`` (default), the baseline and the
        ``percentile`` of each task with critical tasks and milestones marked;
        ``"criticality"``, the share of samples each task is critical; or ``"finish"``, the
        cumulative probability of the finish with the baseline marked."""
        from kerteriz.charts import schedule_simulation_chart

        return schedule_simulation_chart(self, kind, percentile, title)

    def __repr__(self) -> str:
        return (
            f"ScheduleSimulation(schedule={self.schedule.name!r}, n={self.result.n}, "
            f"seed={self.result.seed}, baseline={self.baseline.duration:g}, "
            f"mean={self.result.values('duration').mean():g})"
        )


def _find_cycle(successors: list[list[int]], remaining: set[int]) -> list[int]:
    """A cycle among ``remaining`` (nodes left after Kahn's algorithm), closed by repeating
    its first node."""
    start = min(remaining)
    path: list[int] = []
    position: dict[int, int] = {}
    node = start
    while node not in position:
        position[node] = len(path)
        path.append(node)
        # every remaining node has a remaining predecessor, so following successors that
        # remain does not always work; walk predecessors instead
        node = next(j for j in remaining if node in successors[j])
    cycle = path[position[node] :]
    cycle.reverse()
    return [*cycle, cycle[0]]


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the schedule JSON Schema to ``path``."""
    import json

    text = json.dumps(Schedule.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
