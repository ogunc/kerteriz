"""Read a project plan into a :class:`kerteriz.Schedule`.

:func:`read_mspdi` reads the project XML exchange format (MSPDI) and :func:`read_xer` the
tab separated XER format. Both return an
:class:`ImportedSchedule`: the ``schedule`` and an ``ImportReport`` of what was read and what
was left out.

Durations and lags become working days: work time is divided by the length of a working day
in the file. Task keys are built from the task's identifier in the file so that they are valid
and unique names; the original task name is kept as the task's ``label``.
"""

from __future__ import annotations

import datetime as dt
import keyword
import math
import re
import xml.etree.ElementTree as ET  # noqa: N817
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

from kerteriz.expressions import FUNCTIONS
from kerteriz.schedule import DAY_NAMES, RESERVED, Schedule, ScheduleError

__all__ = [
    "XER_FORMAT",
    "WARNING_KINDS",
    "XML_FORMAT",
    "ImportReport",
    "ImportWarning",
    "ImportedSchedule",
    "ScheduleImportError",
    "read_mspdi",
    "read_xer",
]

XML_FORMAT = "project XML exchange format (MSPDI)"
WARNING_KINDS = (
    "date constraint",
    "task calendar",
    "resource",
    "resource cost",
    "percentage lag",
    "elapsed duration",
    "skipped link",
    "calendar",
)
DEFAULT_WORKING_DAYS = list(DAY_NAMES[:5])


class ScheduleImportError(ScheduleError):
    """A plan file cannot be read.

    ``projects`` lists ``(short name, id)`` of every project when an XER file holds several
    and none was chosen; it is empty otherwise.
    """

    def __init__(self, message: str, projects: Sequence[tuple[str, str]] = ()) -> None:
        super().__init__(message)
        self.projects = tuple(projects)


@dataclass
class ImportWarning:
    """Something present in the file that the schedule does not carry over. ``kind`` is one of
    :data:`WARNING_KINDS`."""

    kind: str
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass
class ImportReport:
    """What an import read and what it left out.

    Attributes
    ----------
    format:
        The source format.
    project:
        The project name.
    tasks, milestones, links:
        Tasks read (milestones included), milestones among them, and links read.
    skipped_tasks, skipped_links:
        Counts of the tasks and links left out, by reason.
    warnings:
        :class:`ImportWarning` items, each with a ``kind`` and a ``message``.
    """

    format: str
    project: str
    tasks: int = 0
    milestones: int = 0
    links: int = 0
    skipped_tasks: dict[str, int] = field(default_factory=dict)
    skipped_links: dict[str, int] = field(default_factory=dict)
    warnings: list[ImportWarning] = field(default_factory=list)

    def warn(self, kind: str, message: str) -> None:
        assert kind in WARNING_KINDS, kind
        self.warnings.append(ImportWarning(kind, message))

    def kinds(self) -> dict[str, int]:
        """Number of warnings by kind."""
        out: dict[str, int] = {}
        for warning in self.warnings:
            out[warning.kind] = out.get(warning.kind, 0) + 1
        return out

    def text(self) -> str:
        """A short plain summary."""

        def counts(d: dict[str, int]) -> str:
            return ", ".join(f"{n} {reason}" for reason, n in d.items()) or "none"

        milestones = f"{self.milestones} milestone{'s' if self.milestones != 1 else ''}"
        lines = [
            f"project: {self.project}",
            f"format: {self.format}",
            f"read: {self.tasks} tasks ({milestones}), {self.links} links",
            f"skipped tasks: {counts(self.skipped_tasks)}",
            f"skipped links: {counts(self.skipped_links)}",
            f"not carried over: {len(self.warnings) or 'nothing'}",
        ]
        lines += [f"  - {warning.message}" for warning in self.warnings]
        return "\n".join(lines)

    def skip_task(self, reason: str) -> None:
        self.skipped_tasks[reason] = self.skipped_tasks.get(reason, 0) + 1

    def skip_link(self, reason: str) -> None:
        self.skipped_links[reason] = self.skipped_links.get(reason, 0) + 1


@dataclass
class ImportedSchedule:
    """The outcome of a reader: the ``schedule`` and the ``report``."""

    schedule: Schedule
    report: ImportReport


# ---------------------------------------------------------------------------
# Shared plan representation
# ---------------------------------------------------------------------------


@dataclass
class _Task:
    key: str
    label: str
    duration: float
    milestone: bool
    cost: float = 0.0


@dataclass
class _Link:
    task: str  # source ids
    pred: str
    type: str
    lag: float


@dataclass
class _Plan:
    name: str
    start: dt.date | None = None
    working_days: list[str] = field(default_factory=lambda: list(DEFAULT_WORKING_DAYS))
    holidays: set[dt.date] = field(default_factory=set)
    tasks: dict[str, _Task] = field(default_factory=dict)  # by source id, in file order
    skipped: dict[str, str] = field(default_factory=dict)  # source id -> label
    links: list[_Link] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)  # source id -> label, every task


def _identifier(text: str, used: set[str]) -> str:
    """A valid, unused task name built from ``text``."""
    key = re.sub(r"[^0-9A-Za-z_]", "_", text)
    if not key or key[0].isdigit() or keyword.iskeyword(key):
        key = f"a_{key}"
    if key in FUNCTIONS or key in RESERVED:
        key = f"a_{key}"
    base, n = key, 2
    while key in used:
        key = f"{base}_{n}"
        n += 1
    used.add(key)
    return key


def _name(plan: _Plan, source: str) -> str:
    """A task as the file names it: its label and identifier."""
    label = plan.labels.get(source)
    if source in plan.tasks:
        source = plan.tasks[source].key
    return f"{label!r} ({source})" if label else source


def _number(value: float) -> int | float:
    """Round away conversion noise and write whole numbers as integers."""
    value = round(value, 9) + 0.0
    return int(value) if value.is_integer() else value


def _assemble(plan: _Plan, report: ImportReport) -> ImportedSchedule:
    """Build and validate the schedule, counting links that cannot be kept."""
    tasks: dict[str, dict[str, Any]] = {}
    for task in plan.tasks.values():
        entry: dict[str, Any] = {"label": task.label, "duration": _number(task.duration)}
        if task.cost:
            entry["cost"] = {"fixed": _number(task.cost)}
        tasks[task.key] = entry
    for link in plan.links:
        if link.task not in plan.tasks:
            report.skip_link("from a skipped task")
            if link.task in plan.skipped:
                report.warn(
                    "skipped link",
                    f"the {link.type} link from {_name(plan, link.pred)} to the skipped task "
                    f"{_name(plan, link.task)} is dropped",
                )
            continue
        if link.pred not in plan.tasks:
            if link.pred in plan.skipped:
                report.skip_link("to a skipped task")
                report.warn(
                    "skipped link",
                    f"the {link.type} link from the skipped task {_name(plan, link.pred)} to "
                    f"{_name(plan, link.task)} is dropped",
                )
            else:
                report.skip_link("unknown task")
            continue
        entry = {"task": plan.tasks[link.pred].key, "type": link.type, "lag": _number(link.lag)}
        tasks[plan.tasks[link.task].key].setdefault("after", []).append(entry)
        report.links += 1
    if not tasks:
        raise ScheduleImportError(f"project {plan.name!r} has no tasks to import")
    d: dict[str, Any] = {"name": plan.name}
    if plan.start is not None:
        d["start"] = plan.start
    d["calendar"] = {"working_days": plan.working_days, "holidays": sorted(plan.holidays)}
    d["tasks"] = tasks
    schedule = Schedule.from_dict(d)
    report.tasks = len(tasks)
    report.milestones = sum(task.milestone for task in plan.tasks.values())
    return ImportedSchedule(schedule, report)


def _date_range(first: dt.date, last: dt.date) -> list[dt.date]:
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


# ---------------------------------------------------------------------------
# Project XML exchange format (MSPDI)
# ---------------------------------------------------------------------------

XML_LINK_TYPES = {0: "FF", 1: "FS", 2: "SF", 3: "SS"}
XML_DAY_TYPES = {1: "sun", 2: "mon", 3: "tue", 4: "wed", 5: "thu", 6: "fri", 7: "sat"}
# duration and lag format codes: elapsed units and percentages (with their estimated variants)
XML_ELAPSED_FORMATS = {4, 6, 8, 10, 12, 20, 36, 38, 40, 42, 44, 52}
XML_PERCENT_FORMATS = {19, 20, 51, 52}
XML_CONSTRAINTS = {
    1: "as late as possible",
    2: "must start on",
    3: "must finish on",
    4: "start no earlier than",
    5: "start no later than",
    6: "finish no earlier than",
    7: "finish no later than",
}
_ISO_DURATION = re.compile(
    r"^P(?:(?P<D>\d+(?:\.\d+)?)D)?"
    r"(?:T(?:(?P<H>\d+(?:\.\d+)?)H)?(?:(?P<M>\d+(?:\.\d+)?)M)?(?:(?P<S>\d+(?:\.\d+)?)S)?)?$"
)
_DECLARATION = re.compile(r"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise ScheduleImportError(f"plan file not found: {path}") from None
    except IsADirectoryError:
        raise ScheduleImportError(f"{path} is a directory, not a plan file") from None


def _refuse_declarations(data: bytes, path: Path) -> None:
    """Refuse DTDs and entity declarations before any parsing."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        text = data.decode("utf-8", errors="replace")
    match = _DECLARATION.search(text)
    if match:
        raise ScheduleImportError(
            f"{path}: refused: the file contains a {match.group(1).upper()} declaration; "
            "files with document type or entity declarations are not read"
        )


def _child(element: ET.Element, tag: str) -> str | None:
    found = element.find(tag)
    if found is None or found.text is None:
        return None
    return found.text.strip() or None


def _int(element: ET.Element, tag: str, where: str, default: int | None = None) -> int | None:
    text = _child(element, tag)
    if text is None:
        return default
    try:
        return int(text)
    except ValueError:
        raise ScheduleImportError(f"{where}: {tag} must be a whole number, got {text!r}") from None


def _float(element: ET.Element, tag: str, where: str) -> float | None:
    text = _child(element, tag)
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        raise ScheduleImportError(f"{where}: {tag} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise ScheduleImportError(f"{where}: {tag} must be finite, got {text!r}")
    return value


def _flag(element: ET.Element, tag: str) -> bool:
    return (_child(element, tag) or "0").lower() in ("1", "true")


def _xml_date(text: str | None, where: str) -> dt.date | None:
    if text is None:
        return None
    try:
        return dt.datetime.fromisoformat(text).date()
    except ValueError:
        raise ScheduleImportError(f"{where}: invalid date {text!r}") from None


def _iso_minutes(text: str, where: str) -> float:
    """Minutes in an ISO 8601 duration such as ``PT40H0M0S``; a day is 24 hours."""
    match = _ISO_DURATION.match(text)
    if match is None or text in ("P", "PT"):
        raise ScheduleImportError(
            f"{where}: unsupported duration {text!r}; expected an ISO 8601 duration such as "
            "PT40H0M0S"
        )
    parts = {k: float(v) if v else 0.0 for k, v in match.groupdict().items()}
    return parts["D"] * 1440 + parts["H"] * 60 + parts["M"] + parts["S"] / 60


def _strip_namespaces(root: ET.Element) -> None:
    for element in root.iter():
        if isinstance(element.tag, str) and element.tag.startswith("{"):
            element.tag = element.tag.split("}", 1)[1]


def read_mspdi(path: str | PathLike[str]) -> ImportedSchedule:
    """Read a plan in the project XML exchange format (MSPDI).

    Carried over: the project name (title) and start date; tasks, without summary tasks and the
    project summary row; milestones as zero duration; durations and lags in working days, from
    the file's minutes per day; the four link types with their lags; the working weekdays and
    non working exception dates of the project calendar; task fixed costs. See the report for
    what is left out.
    """
    p = Path(path)
    data = _read_bytes(p)
    _refuse_declarations(data, p)
    try:
        root = ET.fromstring(data)  # noqa: S314 - declarations are refused above
    except ET.ParseError as exc:
        raise ScheduleImportError(f"{p}: malformed XML: {exc}") from None
    _strip_namespaces(root)
    if root.tag != "Project":
        raise ScheduleImportError(
            f"{p}: not a project XML exchange file: the root element is <{root.tag}>, "
            "expected <Project>"
        )
    where = str(p)
    name = _child(root, "Title") or _child(root, "Name") or p.stem
    if name.lower().endswith(".xml"):
        name = name[:-4] or p.stem
    report = ImportReport(XML_FORMAT, name)
    plan = _Plan(name=name, start=_xml_date(_child(root, "StartDate"), f"{where}: StartDate"))
    minutes_per_day = _int(root, "MinutesPerDay", where, 480) or 480
    if minutes_per_day <= 0:
        minutes_per_day = 480

    _xml_calendar(root, plan, report, where)
    elapsed_day = len(plan.working_days) / 7  # working days per elapsed day

    project_calendar = _child(root, "CalendarUID")
    calendar_names = {
        _child(c, "UID"): _child(c, "Name") or "" for c in root.findall("Calendars/Calendar")
    }
    used: set[str] = set()
    for element in root.findall("Tasks/Task"):
        uid = _child(element, "UID")
        if uid is None:
            raise ScheduleImportError(f"{where}: a task has no UID")
        label = _child(element, "Name") or ""
        task_where = f"{where}: task {uid} ({label!r})"
        if uid in plan.labels:
            raise ScheduleImportError(f"{where}: task UID {uid} is used more than once")
        plan.labels[uid] = label
        for link in element.findall("PredecessorLink"):
            parsed = _xml_link(link, uid, minutes_per_day, elapsed_day, task_where, plan, report)
            if parsed is not None:
                plan.links.append(parsed)
        reason = None
        if _flag(element, "IsNull"):
            reason = "blank row"
        elif uid == "0" or _int(element, "OutlineLevel", task_where) == 0:
            reason = "project summary"
        elif _flag(element, "Summary"):
            reason = "summary"
        elif _child(element, "Active") == "0":
            reason = "inactive"
        elif _flag(element, "ExternalTask"):
            reason = "external"
        if reason is not None:
            plan.skipped[uid] = label
            report.skip_task(reason)
            continue
        milestone = _flag(element, "Milestone")
        duration = 0.0
        text = _child(element, "Duration")
        if not milestone and text is not None:
            minutes = _iso_minutes(text, task_where)
            fmt = _int(element, "DurationFormat", task_where, 7)
            if fmt in XML_ELAPSED_FORMATS:
                duration = minutes / 1440 * elapsed_day
                report.warn(
                    "elapsed duration",
                    f"task {uid} ({label!r}): the elapsed duration of {minutes / 1440:g} "
                    f"calendar days is converted to {_number(duration)} working days",
                )
            else:
                duration = minutes / minutes_per_day
        _xml_task_warnings(element, uid, label, project_calendar, calendar_names, report)
        fixed = _float(element, "FixedCost", task_where) or 0.0
        plan.tasks[uid] = _Task(
            key=_identifier(f"t{uid}", used),
            label=label,
            duration=duration,
            milestone=milestone,
            cost=fixed / 100,  # currency values are stored in hundredths
        )
    _xml_resource_warnings(root, where, report)
    return _assemble(plan, report)


def _xml_task_warnings(
    element: ET.Element,
    uid: str,
    label: str,
    project_calendar: str | None,
    calendar_names: dict[str | None, str],
    report: ImportReport,
) -> None:
    where = f"task {uid} ({label!r})"
    constraint = _child(element, "ConstraintType")
    if constraint not in (None, "0"):
        kind = XML_CONSTRAINTS.get(int(constraint), f"type {constraint}")
        date = _child(element, "ConstraintDate")
        on = f" {date[:10]}" if date and kind != "as late as possible" else ""
        report.warn("date constraint", f"{where}: the constraint {kind}{on} is not carried over")
    deadline = _child(element, "Deadline")
    if deadline is not None:
        report.warn("date constraint", f"{where}: the deadline {deadline[:10]} is not carried over")
    calendar = _child(element, "CalendarUID")
    if calendar not in (None, "-1", project_calendar):
        name = calendar_names.get(calendar) or calendar
        report.warn(
            "task calendar",
            f"{where}: its own calendar {name!r} is not carried over; the project calendar is used",
        )


def _xml_resource_warnings(root: ET.Element, where: str, report: ImportReport) -> None:
    resources = [
        r
        for r in root.findall("Resources/Resource")
        if _child(r, "UID") != "0" and not _flag(r, "IsNull")
    ]
    assignments = root.findall("Assignments/Assignment")
    if resources or assignments:
        report.warn(
            "resource",
            f"{len(resources)} resource(s) and {len(assignments)} assignment(s) are not "
            "carried over",
        )
    rated = [
        r
        for r in resources
        if any(
            (_float(r, tag, f"{where}: resource {_child(r, 'UID')}") or 0) > 0
            for tag in ("StandardRate", "OvertimeRate", "CostPerUse")
        )
    ]
    costed = [
        a
        for a in assignments
        if (_float(a, "Cost", f"{where}: assignment {_child(a, 'UID')}") or 0) > 0
    ]
    if rated or costed:
        report.warn(
            "resource cost",
            f"resource costs ({len(rated)} resource rate(s), {len(costed)} assignment "
            "cost(s)) are not carried over; only fixed task costs are",
        )


def _xml_link(
    link: ET.Element,
    uid: str,
    minutes_per_day: int,
    elapsed_day: float,
    where: str,
    plan: _Plan,
    report: ImportReport,
) -> _Link | None:
    pred = _child(link, "PredecessorUID")
    if pred is None:
        raise ScheduleImportError(f"{where}: a predecessor link has no PredecessorUID")
    if _flag(link, "CrossProject"):
        report.skip_link("other project")
        return None
    code = _int(link, "Type", where, 1)
    if code not in XML_LINK_TYPES:
        raise ScheduleImportError(
            f"{where}: unknown link type {code} after task {pred}; expected 0 (FF), 1 (FS), "
            "2 (SF) or 3 (SS)"
        )
    tenths = _float(link, "LinkLag", where) or 0.0
    fmt = _int(link, "LagFormat", where, 7)
    if fmt in XML_PERCENT_FORMATS:
        if tenths:
            report.warn(
                "percentage lag",
                f"task {uid} ({plan.labels.get(uid, '')!r}): the percentage lag after task "
                f"{pred} is not supported; the link is kept with lag 0",
            )
        lag = 0.0
    elif fmt in XML_ELAPSED_FORMATS:
        lag = tenths / 10 / 1440 * elapsed_day
        report.warn(
            "elapsed duration",
            f"task {uid} ({plan.labels.get(uid, '')!r}): the elapsed lag of "
            f"{tenths / 14400:g} calendar days after task {pred} is converted to "
            f"{_number(lag)} working days",
        )
    else:
        lag = tenths / 10 / minutes_per_day
    return _Link(uid, pred, XML_LINK_TYPES[code], lag)


def _xml_calendar(root: ET.Element, plan: _Plan, report: ImportReport, where: str) -> None:
    """Working weekdays and non working dates of the project calendar and its base calendars."""
    calendars = {}
    for element in root.findall("Calendars/Calendar"):
        uid = _child(element, "UID")
        if uid is not None:
            calendars[uid] = element
    uid = _child(root, "CalendarUID")
    if uid not in calendars:
        report.warn(
            "calendar",
            "the project calendar was not found; Monday to Friday without holidays is used",
        )
        return
    days: dict[str, bool] = {}
    seen: set[str] = set()
    while uid in calendars and uid not in seen:
        seen.add(uid)
        calendar = calendars[uid]
        cal_where = f"{where}: calendar {uid}"
        for weekday in calendar.findall("WeekDays/WeekDay"):
            kind = _int(weekday, "DayType", cal_where)
            working = _flag(weekday, "DayWorking")
            if kind in XML_DAY_TYPES:
                days.setdefault(XML_DAY_TYPES[kind], working)
            elif kind == 0:  # an exception in the older layout
                for period in weekday.findall("TimePeriod"):
                    _xml_exception(period, working, None, plan, report, cal_where)
        for exception in calendar.findall("Exceptions/Exception"):
            label = _child(exception, "Name") or "an exception"
            if _child(exception, "Type") not in (None, "1") or _child(exception, "Period") not in (
                None,
                "1",
            ):
                report.warn(
                    "calendar",
                    f"calendar {uid}: the recurring exception {label!r} is not carried over",
                )
                continue
            for period in exception.findall("TimePeriod"):
                _xml_exception(
                    period, _flag(exception, "DayWorking"), label, plan, report, cal_where
                )
        uid = _child(calendar, "BaseCalendarUID")
    working = [day for day in DAY_NAMES if days.get(day, day in DEFAULT_WORKING_DAYS)]
    if not working:
        raise ScheduleImportError(f"{where}: the project calendar has no working weekday")
    plan.working_days = working


def _xml_exception(
    period: ET.Element,
    working: bool,
    label: str | None,
    plan: _Plan,
    report: ImportReport,
    where: str,
) -> None:
    first = _xml_date(_child(period, "FromDate"), f"{where}: FromDate")
    to_text = _child(period, "ToDate")
    last = _xml_date(to_text, f"{where}: ToDate")
    if first is None or last is None or last < first:
        raise ScheduleImportError(f"{where}: a calendar exception needs FromDate <= ToDate")
    if last > first and dt.datetime.fromisoformat(to_text).time() == dt.time(0):  # type: ignore[arg-type]
        last -= dt.timedelta(days=1)  # an end at midnight closes the previous day
    if working:
        report.warn(
            "calendar",
            f"the working exception {label or ''!r} from {first} to {last} is not carried over",
        )
        return
    plan.holidays.update(_date_range(first, last))


# ---------------------------------------------------------------------------
# XER
# ---------------------------------------------------------------------------

XER_FORMAT = "XER"
XER_LINK_TYPES = {"PR_FS": "FS", "PR_SS": "SS", "PR_FF": "FF", "PR_SF": "SF"}
XER_SKIPPED_TYPES = {"TT_WBS": "WBS summary", "TT_LOE": "level of effort"}
XER_MILESTONE_TYPES = {"TT_Mile", "TT_FinMile"}
XER_TASK_TYPES = {"TT_Task", "TT_Rsrc", "TT_WBS", "TT_LOE", *XER_MILESTONE_TYPES}
XER_DAY_NUMBERS = {
    "1": "sun",
    "2": "mon",
    "3": "tue",
    "4": "wed",
    "5": "thu",
    "6": "fri",
    "7": "sat",
}
XER_CONSTRAINTS = {
    "CS_ALAP": "as late as possible",
    "CS_MEO": "finish on",
    "CS_MEOA": "finish on or after",
    "CS_MEOB": "finish on or before",
    "CS_MANDFIN": "mandatory finish",
    "CS_MANDSTART": "mandatory start",
    "CS_MSO": "start on",
    "CS_MSOA": "start on or after",
    "CS_MSOB": "start on or before",
}
XER_DATE_ORIGIN = dt.date(1899, 12, 30)  # calendar exception dates count days from here
DEFAULT_HOURS_PER_DAY = 8.0


def _xer_tables(path: Path) -> dict[str, list[dict[str, str]]]:
    """The tables of an XER file: name to rows, each row a dict of field to text."""
    data = _read_bytes(path)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - cp1252 leaves few bytes undecodable
        raise ScheduleImportError(f"{path}: the file is neither UTF-8 nor cp1252 text")
    lines = text.splitlines()
    first = next((line for line in lines if line.strip()), "")
    if not first.startswith("ERMHDR"):
        raise ScheduleImportError(f"{path}: not an XER file: the first line must start with ERMHDR")
    tables: dict[str, list[dict[str, str]]] = {}
    table: str | None = None
    fields: list[str] | None = None
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.startswith("ERMHDR"):
            continue
        parts = line.split("\t")
        marker = parts[0].strip()
        if marker == "%T":
            if len(parts) < 2 or not parts[1].strip():
                raise ScheduleImportError(f"{path}, line {number}: %T needs a table name")
            table = parts[1].strip()
            fields = None
            tables.setdefault(table, [])
        elif marker == "%F":
            if table is None:
                raise ScheduleImportError(f"{path}, line {number}: %F before any %T table line")
            fields = [f.strip() for f in parts[1:]]
        elif marker == "%R":
            if table is None or fields is None:
                raise ScheduleImportError(
                    f"{path}, line {number}: %R before the %T and %F lines of its table"
                )
            values = parts[1:]
            if len(values) > len(fields):
                raise ScheduleImportError(
                    f"{path}, line {number}: {len(values)} values for the {len(fields)} "
                    f"fields of table {table}"
                )
            values += [""] * (len(fields) - len(values))
            tables[table].append(dict(zip(fields, values, strict=True)))
        elif marker == "%E":
            break
        else:
            raise ScheduleImportError(
                f"{path}, line {number}: expected a line starting with %T, %F, %R or %E, got "
                f"{line[:40]!r}"
            )
    for required in ("PROJECT", "TASK"):
        if required not in tables:
            raise ScheduleImportError(f"{path}: the file has no {required} table")
    return tables


def _xer_float(row: dict[str, str], name: str, where: str) -> float | None:
    text = row.get(name, "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        raise ScheduleImportError(f"{where}: {name} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise ScheduleImportError(f"{where}: {name} must be finite, got {text!r}")
    return value


def _xer_date(text: str, where: str) -> dt.date | None:
    text = text.strip()
    if not text:
        return None
    try:
        return dt.datetime.fromisoformat(text).date()
    except ValueError:
        raise ScheduleImportError(f"{where}: invalid date {text!r}") from None


class _Node:
    """A node of the nested calendar data: ``(0||name(params)(children))``."""

    __slots__ = ("name", "params", "children")

    def __init__(self, name: str, params: str, children: list[_Node]) -> None:
        self.name = name
        self.params = params
        self.children = children

    def find(self, name: str) -> _Node | None:
        for child in self.children:
            if child.name == name:
                return child
            found = child.find(name)
            if found is not None:
                return found
        return None


def _parse_calendar_data(text: str) -> _Node:
    """Parse the nested calendar data text; raises ``ValueError`` when it does not follow the
    layout."""
    pos = 0

    def skip() -> None:
        nonlocal pos
        while pos < len(text) and (text[pos].isspace() or text[pos] == "\x7f"):
            pos += 1

    def node() -> _Node:
        nonlocal pos
        skip()
        if text[pos] != "(":
            raise ValueError(f"expected '(' at {pos}")
        bars = text.index("||", pos)
        open_params = text.index("(", bars)
        name = text[bars + 2 : open_params].strip()
        close_params = text.index(")", open_params)
        params = text[open_params + 1 : close_params]
        pos = close_params + 1
        skip()
        if text[pos] != "(":
            raise ValueError(f"expected '(' at {pos}")
        pos += 1
        children = []
        skip()
        while text[pos] != ")":
            children.append(node())
            skip()
        pos += 1
        skip()
        if text[pos] != ")":
            raise ValueError(f"expected ')' at {pos}")
        pos += 1
        return _Node(name, params, children)

    try:
        return node()
    except IndexError:
        raise ValueError("unexpected end of calendar data") from None


def _xer_calendar(row: dict[str, str] | None, plan: _Plan, report: ImportReport) -> None:
    """Working weekdays and holidays of the project's default calendar."""
    if row is None:
        report.warn(
            "calendar",
            "the project's default calendar was not found; Monday to Friday without holidays "
            "is used",
        )
        return
    name = row.get("clndr_name", "") or row.get("clndr_id", "")
    try:
        root = _parse_calendar_data(row.get("clndr_data", ""))
        week = root.find("DaysOfWeek")
        if week is None:
            raise ValueError("no DaysOfWeek")
        days = {XER_DAY_NUMBERS[c.name]: bool(c.children) for c in week.children}
    except (ValueError, KeyError):
        report.warn(
            "calendar",
            f"the calendar data of the default calendar {name!r} could not be read; Monday to "
            "Friday without holidays is used",
        )
        return
    working = [day for day in DAY_NAMES if days.get(day, day in DEFAULT_WORKING_DAYS)]
    if not working:
        report.warn(
            "calendar",
            f"the default calendar {name!r} has no working weekday; Monday to Friday is used",
        )
        working = list(DEFAULT_WORKING_DAYS)
    plan.working_days = working
    exceptions = root.find("Exceptions")
    for child in exceptions.children if exceptions is not None else []:
        match = re.fullmatch(r"\s*d\|(\d+)\s*", child.params)
        if match is None:
            report.warn("calendar", f"calendar {name!r}: an unreadable exception is left out")
            continue
        day = XER_DATE_ORIGIN + dt.timedelta(days=int(match.group(1)))
        if child.children:
            report.warn(
                "calendar",
                f"calendar {name!r}: the working exception on {day} is not carried over",
            )
        else:
            plan.holidays.add(day)


def read_xer(path: str | PathLike[str], project: str | None = None) -> ImportedSchedule:
    """Read a plan in the XER format.

    ``project`` selects one project, by short name or id, in a file that holds several; it is
    required then. Carried over: the project name and planned start; activities, without WBS
    summary and level of effort activities; milestones as zero duration; original durations
    and lags in working days, from the hours per day of the activity's calendar (else the
    project's default calendar, else 8); the four relationship types with their lags; the
    working weekdays and holidays of the project's default calendar; expenses as task fixed
    costs. See the report for what is left out.
    """
    p = Path(path)
    tables = _xer_tables(p)
    where = str(p)
    projects = tables["PROJECT"]
    if not projects:
        raise ScheduleImportError(f"{where}: the PROJECT table is empty")
    if project is None:
        if len(projects) > 1:
            listed = ", ".join(
                f"{row.get('proj_short_name', '')!r} (id {row.get('proj_id', '')})"
                for row in projects
            )
            raise ScheduleImportError(
                f"{where} holds {len(projects)} projects; choose one with project=...: {listed}",
                [(row.get("proj_short_name", ""), row.get("proj_id", "")) for row in projects],
            )
        chosen = projects[0]
    else:
        matches = [
            row
            for row in projects
            if project in (row.get("proj_short_name", ""), row.get("proj_id", ""))
        ]
        if not matches:
            listed = ", ".join(repr(row.get("proj_short_name", "")) for row in projects)
            raise ScheduleImportError(f"{where}: no project {project!r}; projects: {listed}")
        chosen = matches[0]
    proj_id = chosen.get("proj_id", "")
    name = chosen.get("proj_short_name", "") or p.stem
    for row in tables.get("PROJWBS", []):
        if row.get("proj_id") == proj_id and row.get("proj_node_flag") == "Y":
            name = row.get("wbs_name", "") or name
            break
    report = ImportReport(XER_FORMAT, name)
    plan = _Plan(
        name=name,
        start=_xer_date(chosen.get("plan_start_date", ""), f"{where}: plan_start_date"),
    )

    calendars = {row.get("clndr_id", ""): row for row in tables.get("CALENDAR", [])}
    default_id = chosen.get("clndr_id", "")
    if default_id not in calendars:
        default_id = next(
            (cid for cid, row in calendars.items() if row.get("default_flag") == "Y"), ""
        )
    default = calendars.get(default_id)
    _xer_calendar(default, plan, report)

    def hours_per_day(calendar_id: str) -> float:
        for row in (calendars.get(calendar_id), default):
            if row is not None:
                value = _xer_float(row, "day_hr_cnt", f"{where}: calendar {calendar_id}")
                if value is not None and value > 0:
                    return value
        return DEFAULT_HOURS_PER_DAY

    costs: dict[str, float] = {}
    for row in tables.get("PROJCOST", []):
        if row.get("proj_id") == proj_id:
            value = _xer_float(row, "target_cost", f"{where}: expense") or 0.0
            costs[row.get("task_id", "")] = costs.get(row.get("task_id", ""), 0.0) + value

    used: set[str] = set()
    hours: dict[str, float] = {}
    for row in tables["TASK"]:
        if row.get("proj_id") != proj_id:
            continue
        task_id = row.get("task_id", "")
        if not task_id:
            raise ScheduleImportError(f"{where}: an activity has no task_id")
        code = row.get("task_code", "") or task_id
        label = row.get("task_name", "")
        task_where = f"{where}: activity {code} ({label!r})"
        if task_id in plan.labels:
            raise ScheduleImportError(f"{where}: task_id {task_id} is used more than once")
        plan.labels[task_id] = label
        hours[task_id] = hours_per_day(row.get("clndr_id", ""))
        kind = row.get("task_type", "")
        if kind not in XER_TASK_TYPES:
            raise ScheduleImportError(f"{task_where}: unknown activity type {kind!r}")
        if kind in XER_SKIPPED_TYPES:
            plan.skipped[task_id] = label
            report.skip_task(XER_SKIPPED_TYPES[kind])
            continue
        _xer_task_warnings(row, code, label, default_id, calendars, report)
        milestone = kind in XER_MILESTONE_TYPES
        duration = 0.0
        if not milestone:
            value = _xer_float(row, "target_drtn_hr_cnt", task_where) or 0.0
            if value < 0:
                raise ScheduleImportError(f"{task_where}: negative original duration {value}")
            duration = value / hours[task_id]
        plan.tasks[task_id] = _Task(
            key=_identifier(code, used),
            label=label,
            duration=duration,
            milestone=milestone,
            cost=costs.get(task_id, 0.0),
        )

    for row in tables.get("TASKPRED", []):
        task_id = row.get("task_id", "")
        if task_id not in plan.labels:
            continue  # a relationship of another project
        pred = row.get("pred_task_id", "")
        link_where = f"{where}: relationship {row.get('task_pred_id', '')}"
        if row.get("pred_proj_id", proj_id) not in ("", proj_id):
            report.skip_link("other project")
            continue
        kind = row.get("pred_type", "PR_FS") or "PR_FS"
        if kind not in XER_LINK_TYPES:
            raise ScheduleImportError(
                f"{link_where}: unknown relationship type {kind!r}; expected PR_FS, PR_SS, "
                "PR_FF or PR_SF"
            )
        lag = (_xer_float(row, "lag_hr_cnt", link_where) or 0.0) / hours[task_id]
        plan.links.append(_Link(task_id, pred, XER_LINK_TYPES[kind], lag))

    assignments = [r for r in tables.get("TASKRSRC", []) if r.get("task_id") in plan.tasks]
    if assignments:
        report.warn(
            "resource",
            f"{len({r.get('rsrc_id') for r in assignments})} resource(s) and "
            f"{len(assignments)} assignment(s) are not carried over",
        )
        costed = [
            r
            for r in assignments
            if (_xer_float(r, "target_cost", f"{where}: assignment") or 0) > 0
        ]
        if costed:
            report.warn(
                "resource cost",
                f"resource costs ({len(costed)} assignment cost(s)) are not carried over; "
                "only expenses are",
            )
    return _assemble(plan, report)


def _xer_task_warnings(
    row: dict[str, str],
    code: str,
    label: str,
    default_id: str,
    calendars: dict[str, dict[str, str]],
    report: ImportReport,
) -> None:
    where = f"activity {code} ({label!r})"
    for type_field, date_field in (("cstr_type", "cstr_date"), ("cstr_type2", "cstr_date2")):
        constraint = row.get(type_field, "").strip()
        if constraint:
            kind = XER_CONSTRAINTS.get(constraint, constraint)
            date = row.get(date_field, "").strip()
            on = f" {date[:10]}" if date and constraint != "CS_ALAP" else ""
            report.warn(
                "date constraint", f"{where}: the constraint {kind}{on} is not carried over"
            )
    calendar = row.get("clndr_id", "").strip()
    if calendar and calendar != default_id:
        name = calendars.get(calendar, {}).get("clndr_name") or calendar
        report.warn(
            "task calendar",
            f"{where}: its own calendar {name!r} is not carried over; the project's default "
            "calendar is used",
        )
