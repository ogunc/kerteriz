"""Read a project plan into a :class:`kerteriz.Schedule`.

:func:`read_mspdi` reads the project XML exchange format (MSPDI). Both return an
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
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

from kerteriz.expressions import FUNCTIONS
from kerteriz.schedule import DAY_NAMES, RESERVED, Schedule, ScheduleError

__all__ = [
    "XML_FORMAT",
    "ImportReport",
    "ImportWarning",
    "ImportedSchedule",
    "ScheduleImportError",
    "read_mspdi",
]

XML_FORMAT = "project XML exchange format (MSPDI)"
DEFAULT_WORKING_DAYS = list(DAY_NAMES[:5])


class ScheduleImportError(ScheduleError):
    """A plan file cannot be read."""


@dataclass
class ImportWarning:
    """Something present in the file that the schedule does not carry over."""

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
        self.warnings.append(ImportWarning(kind, message))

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
            continue
        if link.pred not in plan.tasks:
            report.skip_link("to a skipped task" if link.pred in plan.skipped else "unknown task")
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
            else:
                duration = minutes / minutes_per_day
        fixed = _float(element, "FixedCost", task_where) or 0.0
        plan.tasks[uid] = _Task(
            key=_identifier(f"t{uid}", used),
            label=label,
            duration=duration,
            milestone=milestone,
            cost=fixed / 100,  # currency values are stored in hundredths
        )
    return _assemble(plan, report)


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
