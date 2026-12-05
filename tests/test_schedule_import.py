"""Tests for reading plans from the project XML exchange format (MSPDI) and XER."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import yaml

from kerteriz import (
    Schedule,
    ScheduleError,
    ScheduleImportError,
    read_mspdi,
    read_xer,
)
from kerteriz.schedule_import import WARNING_KINDS, XER_FORMAT, XML_FORMAT

DATA = Path(__file__).parent / "data"
PLAN_XML = DATA / "plan.xml"
PLAN_XER = DATA / "plan.xer"
TWO_PROJECTS = DATA / "two_projects.xer"

LABELS = [
    "Design",
    "Permits",
    "Order materials",
    "Foundation",
    "Concrete curing",
    "Framing",
    "Roofing",
    "Electrical",
    "Inspection",
    "Site security",
]


def content(schedule: Schedule) -> dict:
    """The schedule without keys: tasks by label, links by predecessor label."""
    d = schedule.to_dict()
    labels = {key: task["label"] for key, task in d["tasks"].items()}
    tasks = {
        task["label"]: (
            task["duration"],
            task.get("cost"),
            [(labels[link["task"]], link["type"], link["lag"]) for link in task.get("after", [])],
        )
        for task in d["tasks"].values()
    }
    return {
        "name": d["name"],
        "start": d["start"],
        "calendar": d["calendar"],
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# The fixtures
# ---------------------------------------------------------------------------


def test_both_files_give_the_same_schedule():
    xml = read_mspdi(PLAN_XML).schedule
    xer = read_xer(PLAN_XER).schedule
    assert content(xml) == content(xer)
    c = content(xml)
    assert list(c["tasks"]) == LABELS
    assert c["name"] == "House extension"
    assert c["start"] == dt.date(2027, 3, 1)
    assert c["calendar"] == {
        "working_days": ["mon", "tue", "wed", "thu", "fri"],
        "holidays": [dt.date(2027, 3, 29)],
    }
    tasks = c["tasks"]
    assert tasks["Design"] == (10, {"fixed": 5000}, [])
    assert tasks["Order materials"] == (8, None, [("Design", "SS", 3)])
    assert tasks["Foundation"][2] == [("Permits", "FS", 2), ("Order materials", "FS", -2)]
    assert tasks["Concrete curing"][0] == 5
    assert tasks["Roofing"][2] == [("Framing", "SS", 0)]
    assert tasks["Electrical"][2] == [("Framing", "FF", 2)]
    assert tasks["Inspection"][0] == 0
    # the link from the summary task is dropped
    assert tasks["Site security"][2] == [("Inspection", "SF", 0)]


def test_keys_are_identifiers_and_labels_keep_names():
    xml = read_mspdi(PLAN_XML).schedule
    xer = read_xer(PLAN_XER).schedule
    assert xml.task_names[:3] == ("t1", "t2", "t3")
    assert xer.task_names[:3] == ("A_1000", "A_1010", "A_1020")
    assert list(xml.labels().values()) == LABELS
    assert list(xer.labels().values()) == LABELS


@pytest.mark.parametrize("read", [lambda: read_mspdi(PLAN_XML), lambda: read_xer(PLAN_XER)])
def test_critical_path_of_each_import(read):
    imported = read()
    schedule = imported.schedule
    path = schedule.critical_path()
    labels = schedule.labels()
    table = path.table.rename(index=labels)
    # hand computed: see the plan in the fixtures
    expected = {
        "Design": (0, 10, 0),
        "Permits": (10, 25, 0),
        "Order materials": (3, 11, 18),
        "Foundation": (27, 33, 0),
        "Concrete curing": (33, 38, 0),
        "Framing": (38, 48, 0),
        "Roofing": (38, 42, 8),
        "Electrical": (45, 50, 0),
        "Inspection": (50, 50, 0),
        "Site security": (47, 50, 0),
    }
    for label, (start, finish, slack) in expected.items():
        row = table.loc[label]
        assert row["early_start"] == pytest.approx(start)
        assert row["early_finish"] == pytest.approx(finish)
        assert row["total_float"] == pytest.approx(slack)
    assert path.duration == pytest.approx(50)
    assert [labels[t] for t in path.critical_tasks] == [
        "Design",
        "Permits",
        "Foundation",
        "Concrete curing",
        "Framing",
        "Electrical",
        "Site security",
        "Inspection",
    ]
    # 50 working days from Monday 1 March 2027, Easter Monday off: the last day is 10 May
    assert path.finish_date == dt.date(2027, 5, 10)
    assert path.cost == pytest.approx(5000)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def test_report_of_the_xml_file():
    report = read_mspdi(PLAN_XML).report
    assert report.format == XML_FORMAT
    assert report.project == "House extension"
    assert (report.tasks, report.milestones, report.links) == (10, 1, 11)
    assert report.skipped_tasks == {"project summary": 1, "summary": 1}
    assert report.skipped_links == {"to a skipped task": 1}
    assert report.kinds() == {
        "elapsed duration": 1,
        "date constraint": 1,
        "percentage lag": 1,
        "task calendar": 1,
        "resource": 1,
        "resource cost": 1,
        "skipped link": 1,
    }
    messages = [w.message for w in report.warnings]
    assert any("Framing" in m and "start no earlier than 2027-05-03" in m for m in messages)
    assert any("Six day week" in m for m in messages)
    assert any("Structure" in m and "Site security" in m for m in messages)


def test_report_of_the_xer_file():
    report = read_xer(PLAN_XER).report
    assert report.format == XER_FORMAT
    assert report.project == "House extension"
    assert (report.tasks, report.milestones, report.links) == (10, 1, 11)
    assert report.skipped_tasks == {"WBS summary": 1, "level of effort": 1}
    assert report.skipped_links == {"to a skipped task": 1, "from a skipped task": 1}
    assert report.kinds() == {
        "date constraint": 1,
        "task calendar": 1,
        "resource": 1,
        "resource cost": 1,
        "skipped link": 2,
    }
    messages = [w.message for w in report.warnings]
    assert any("start on or after 2027-05-03" in m for m in messages)
    assert any("Site supervision" in m for m in messages)


def test_report_text():
    text = read_mspdi(PLAN_XML).report.text()
    lines = text.splitlines()
    assert lines[:6] == [
        "project: House extension",
        f"format: {XML_FORMAT}",
        "read: 10 tasks (1 milestone), 11 links",
        "skipped tasks: 1 project summary, 1 summary",
        "skipped links: 1 to a skipped task",
        "not carried over: 7",
    ]
    assert len(lines) == 13
    assert all(line.startswith("  - ") for line in lines[6:])


def test_every_warning_kind_is_exercised():
    kinds = set(read_mspdi(PLAN_XML).report.kinds()) | set(read_xer(PLAN_XER).report.kinds())
    assert kinds | {"calendar"} == set(WARNING_KINDS)


# ---------------------------------------------------------------------------
# Small files written in the tests
# ---------------------------------------------------------------------------


def xml_file(
    tmp_path: Path,
    tasks: str,
    minutes_per_day: int = 480,
    calendars: str | None = None,
    head: str = "",
    namespace: bool = True,
) -> Path:
    if calendars is None:
        calendars = """
        <Calendar><UID>1</UID><Name>Standard</Name>
          <WeekDays>
            <WeekDay><DayType>1</DayType><DayWorking>0</DayWorking></WeekDay>
            <WeekDay><DayType>7</DayType><DayWorking>0</DayWorking></WeekDay>
          </WeekDays>
        </Calendar>"""
    # any default namespace is accepted; the fixture plan.xml has the format's own
    xmlns = ' xmlns="urn:example:project"' if namespace else ""
    text = f"""<?xml version="1.0" encoding="UTF-8"?>{head}
<Project{xmlns}>
  <Name>small.xml</Name>
  <StartDate>2027-01-04T08:00:00</StartDate>
  <MinutesPerDay>{minutes_per_day}</MinutesPerDay>
  <CalendarUID>1</CalendarUID>
  <Calendars>{calendars}</Calendars>
  <Tasks>{tasks}</Tasks>
</Project>
"""
    path = tmp_path / "small.xml"
    path.write_text(text, encoding="utf-8")
    return path


def xml_task(uid: int, duration: str = "PT8H0M0S", links: str = "", extra: str = "") -> str:
    return (
        f"<Task><UID>{uid}</UID><Name>Task {uid}</Name><OutlineLevel>1</OutlineLevel>"
        f"<Duration>{duration}</Duration><DurationFormat>7</DurationFormat>{extra}{links}"
        "</Task>"
    )


def xml_link(pred: int, kind: int = 1, lag: int = 0, fmt: int = 7) -> str:
    return (
        f"<PredecessorLink><PredecessorUID>{pred}</PredecessorUID><Type>{kind}</Type>"
        f"<LinkLag>{lag}</LinkLag><LagFormat>{fmt}</LagFormat></PredecessorLink>"
    )


XER_WEEK = (
    "(0||CalendarData()((0||DaysOfWeek()((0||1()())"
    + "".join(f"(0||{d}()((0||0(s|08:00|f|16:00)())))" for d in range(2, 7))
    + "(0||7()())))(0||Exceptions()())))"
)


def xer_file(
    tmp_path: Path,
    tasks: list[list],
    links: list[list] | None = None,
    calendars: list[list] | None = None,
    project_calendar: str = "1",
    name: str = "small.xer",
    encoding: str = "utf-8",
) -> Path:
    """tasks: [task_id, clndr_id, task_type, task_code, task_name, hours]; links: [task_id,
    pred_task_id, pred_type, lag_hr_cnt]; calendars: [clndr_id, name, day_hr_cnt, data]."""
    if calendars is None:
        calendars = [["1", "Standard", 8, XER_WEEK]]
    lines = ["ERMHDR\t19.12\t2027-01-01\tProject\tplanner"]
    lines += ["%T\tPROJECT", "%F\tproj_id\tproj_short_name\tclndr_id\tplan_start_date"]
    lines += [f"%R\t1\tSMALL\t{project_calendar}\t2027-01-04 08:00"]
    lines += ["%T\tCALENDAR", "%F\tclndr_id\tdefault_flag\tclndr_name\tday_hr_cnt\tclndr_data"]
    lines += [f"%R\t{c[0]}\tN\t{c[1]}\t{c[2]}\t{c[3]}" for c in calendars]
    lines += [
        "%T\tTASK",
        "%F\ttask_id\tproj_id\tclndr_id\ttask_type\ttask_code\ttask_name\ttarget_drtn_hr_cnt",
    ]
    lines += [f"%R\t{t[0]}\t1\t{t[1]}\t{t[2]}\t{t[3]}\t{t[4]}\t{t[5]}" for t in tasks]
    lines += [
        "%T\tTASKPRED",
        "%F\ttask_pred_id\ttask_id\tpred_task_id\tproj_id\tpred_proj_id\tpred_type\tlag_hr_cnt",
    ]
    lines += [
        f"%R\t{i}\t{lk[0]}\t{lk[1]}\t1\t1\t{lk[2]}\t{lk[3]}"
        for i, lk in enumerate(links or [], start=1)
    ]
    lines.append("%E")
    path = tmp_path / name
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode(encoding))
    return path


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def test_xml_units_with_ten_hour_days(tmp_path):
    tasks = xml_task(1, "PT30H0M0S") + xml_task(2, "PT15H30M0S", xml_link(1, 1, 9000))
    schedule = read_mspdi(xml_file(tmp_path, tasks, minutes_per_day=600)).schedule
    d = schedule.to_dict()["tasks"]
    assert d["t1"]["duration"] == 3
    assert d["t2"]["duration"] == pytest.approx(1.55)
    # lags are in tenths of a minute: 9000 is 15 hours, 1.5 ten hour days
    assert d["t2"]["after"] == [{"task": "t1", "type": "FS", "lag": 1.5}]
    assert schedule.critical_path().duration == pytest.approx(3 + 1.5 + 1.55)


def test_xml_link_type_codes_and_elapsed_lag(tmp_path):
    tasks = (
        xml_task(1)
        + xml_task(2, links=xml_link(1, 0))
        + xml_task(3, links=xml_link(1, 2))
        + xml_task(4, links=xml_link(1, 3))
        # 2 elapsed days (fmt 8) are 2 * 5 / 7 working days in a five day week
        + xml_task(5, links=xml_link(1, 1, 2 * 14400, fmt=8))
    )
    imported = read_mspdi(xml_file(tmp_path, tasks))
    d = imported.schedule.to_dict()["tasks"]
    assert [d[f"t{i}"]["after"][0]["type"] for i in (2, 3, 4, 5)] == ["FF", "SF", "SS", "FS"]
    assert d["t5"]["after"][0]["lag"] == pytest.approx(2 * 5 / 7)
    assert imported.report.kinds() == {"elapsed duration": 1}


def test_xer_units_follow_the_activity_calendar(tmp_path):
    calendars = [["1", "Standard", 10, XER_WEEK], ["2", "Short days", 6, XER_WEEK]]
    tasks = [
        ["11", "1", "TT_Task", "A1", "Ten hour days", 30],
        ["12", "2", "TT_Task", "A2", "Six hour days", 30],
        ["13", "9", "TT_Task", "A3", "Unknown calendar", 30],
    ]
    links = [["12", "11", "PR_FS", 15], ["13", "12", "PR_SS", 3]]
    imported = read_xer(xer_file(tmp_path, tasks, links, calendars))
    d = imported.schedule.to_dict()["tasks"]
    assert d["A1"]["duration"] == 3
    assert d["A2"]["duration"] == 5
    # the lag uses the successor's calendar
    assert d["A2"]["after"][0]["lag"] == pytest.approx(15 / 6)
    # an unknown calendar falls back to the project's default calendar
    assert d["A3"]["duration"] == 3
    assert d["A3"]["after"][0]["lag"] == pytest.approx(0.3)
    assert imported.report.kinds() == {"task calendar": 2}
    assert imported.schedule.to_dict()["calendar"]["working_days"] == [
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
    ]


def test_xer_hours_per_day_default_to_eight(tmp_path):
    tasks = [["11", "", "TT_Task", "A1", "One", 20], ["12", "", "TT_Mile", "M1", "Done", 0]]
    imported = read_xer(
        xer_file(tmp_path, tasks, [["12", "11", "PR_FS", 0]], calendars=[], project_calendar="")
    )
    d = imported.schedule.to_dict()
    assert d["tasks"]["A1"]["duration"] == 2.5
    assert d["calendar"]["working_days"] == ["mon", "tue", "wed", "thu", "fri"]
    assert imported.report.kinds() == {"calendar": 1}
    assert imported.report.milestones == 1


# ---------------------------------------------------------------------------
# Calendars
# ---------------------------------------------------------------------------


def test_xml_calendar_layouts(tmp_path):
    calendars = """
    <Calendar><UID>0</UID><Name>Base</Name>
      <WeekDays>
        <WeekDay><DayType>1</DayType><DayWorking>0</DayWorking></WeekDay>
        <WeekDay><DayType>7</DayType><DayWorking>1</DayWorking></WeekDay>
        <WeekDay><DayType>0</DayType><DayWorking>0</DayWorking>
          <TimePeriod><FromDate>2027-01-06T00:00:00</FromDate>
            <ToDate>2027-01-08T00:00:00</ToDate></TimePeriod></WeekDay>
      </WeekDays>
    </Calendar>
    <Calendar><UID>1</UID><Name>Derived</Name><BaseCalendarUID>0</BaseCalendarUID>
      <WeekDays><WeekDay><DayType>2</DayType><DayWorking>0</DayWorking></WeekDay></WeekDays>
      <Exceptions>
        <Exception><TimePeriod><FromDate>2027-02-01T00:00:00</FromDate>
          <ToDate>2027-02-01T23:59:00</ToDate></TimePeriod><Name>Day off</Name>
          <Type>1</Type><DayWorking>0</DayWorking></Exception>
        <Exception><TimePeriod><FromDate>2027-01-01T00:00:00</FromDate>
          <ToDate>2027-12-31T23:59:00</ToDate></TimePeriod><Name>Yearly</Name>
          <Type>2</Type><DayWorking>0</DayWorking></Exception>
        <Exception><TimePeriod><FromDate>2027-03-07T00:00:00</FromDate>
          <ToDate>2027-03-07T23:59:00</ToDate></TimePeriod><Name>Extra Sunday</Name>
          <Type>1</Type><DayWorking>1</DayWorking></Exception>
      </Exceptions>
    </Calendar>"""
    imported = read_mspdi(xml_file(tmp_path, xml_task(1), calendars=calendars))
    calendar = imported.schedule.to_dict()["calendar"]
    # Monday off in the derived calendar, Saturday on in the base, the rest by default
    assert calendar["working_days"] == ["tue", "wed", "thu", "fri", "sat"]
    # an end at midnight closes the day before
    assert calendar["holidays"] == [
        dt.date(2027, 1, 6),
        dt.date(2027, 1, 7),
        dt.date(2027, 2, 1),
    ]
    assert imported.report.kinds() == {"calendar": 2}


def test_xml_without_its_calendar_uses_monday_to_friday(tmp_path):
    imported = read_mspdi(xml_file(tmp_path, xml_task(1), calendars=""))
    assert imported.schedule.to_dict()["calendar"]["working_days"] == [
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
    ]
    assert imported.report.kinds() == {"calendar": 1}


def test_xer_calendar_with_working_exception_and_unreadable_data(tmp_path):
    week = XER_WEEK.replace(
        "(0||Exceptions()())",
        "(0||Exceptions()((0||0(d|46393)())(0||1(d|46397)((0||0(s|08:00|f|12:00)())))))",
    )
    imported = read_xer(
        xer_file(
            tmp_path, [["11", "1", "TT_Task", "A1", "One", 8]], calendars=[["1", "S", 8, week]]
        )
    )
    assert imported.schedule.to_dict()["calendar"]["holidays"] == [dt.date(2027, 1, 6)]
    assert imported.report.kinds() == {"calendar": 1}
    assert "working exception on 2027-01-10" in imported.report.warnings[0].message
    broken = read_xer(
        xer_file(
            tmp_path,
            [["11", "1", "TT_Task", "A1", "One", 8]],
            calendars=[["1", "S", 8, "(0||CalendarData()("]],
        )
    )
    assert broken.report.kinds() == {"calendar": 1}
    assert "could not be read" in broken.report.warnings[0].message


# ---------------------------------------------------------------------------
# Refused and malformed files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "head",
    [
        '<!DOCTYPE Project [<!ENTITY big "lots">]>',
        "<!DOCTYPE Project SYSTEM 'project.dtd'>",
        '<!ENTITY big "lots">',
    ],
)
def test_xml_with_declarations_is_refused(tmp_path, head):
    path = xml_file(tmp_path, xml_task(1), head=head)
    with pytest.raises(ScheduleImportError, match="refused") as info:
        read_mspdi(path)
    assert str(path) in str(info.value)


def test_utf16_xml_with_doctype_is_refused(tmp_path):
    path = tmp_path / "plan16.xml"
    path.write_text('<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x><Project/>', "utf-16")
    with pytest.raises(ScheduleImportError, match="DOCTYPE"):
        read_mspdi(path)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("<Project><Tasks>", "malformed XML"),
        ("<Plan/>", "root element is <Plan>"),
        ("<Project><Tasks><Task><Name>x</Name></Task></Tasks></Project>", "has no UID"),
    ],
)
def test_malformed_xml_names_the_file(tmp_path, text, match):
    path = tmp_path / "bad.xml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ScheduleImportError, match=match) as info:
        read_mspdi(path)
    assert str(path) in str(info.value)


def test_xml_errors_in_values(tmp_path):
    bad_duration = xml_file(tmp_path, xml_task(1, "8 days"))
    with pytest.raises(ScheduleImportError, match="unsupported duration '8 days'"):
        read_mspdi(bad_duration)
    bad_type = xml_file(tmp_path, xml_task(1) + xml_task(2, links=xml_link(1, 7)))
    with pytest.raises(ScheduleImportError, match="unknown link type 7"):
        read_mspdi(bad_type)
    with pytest.raises(ScheduleImportError, match="not found"):
        read_mspdi(tmp_path / "missing.xml")


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        (["%T\tPROJECT"], "first line must start with ERMHDR"),
        (["ERMHDR\t19.12", "%R\t1"], "line 2: %R before"),
        (["ERMHDR\t19.12", "%F\ta"], "line 2: %F before"),
        (["ERMHDR\t19.12", "%T\tPROJECT", "%F\ta", "%R\t1\t2"], "line 4: 2 values"),
        (["ERMHDR\t19.12", "%T\tPROJECT", "hello"], "line 3: expected a line"),
        (["ERMHDR\t19.12", "%T\tPROJECT", "%F\tproj_id", "%R\t1"], "no TASK table"),
    ],
)
def test_malformed_xer_names_the_file(tmp_path, lines, match):
    path = tmp_path / "bad.xer"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ScheduleImportError, match=match) as info:
        read_xer(path)
    assert str(path) in str(info.value)


def test_xer_errors_in_values(tmp_path):
    with pytest.raises(ScheduleImportError, match="unknown activity type 'TT_Odd'"):
        read_xer(xer_file(tmp_path, [["11", "1", "TT_Odd", "A1", "One", 8]]))
    with pytest.raises(ScheduleImportError, match="target_drtn_hr_cnt must be a number"):
        read_xer(xer_file(tmp_path, [["11", "1", "TT_Task", "A1", "One", "eight"]]))
    tasks = [["11", "1", "TT_Task", "A1", "One", 8], ["12", "1", "TT_Task", "A2", "Two", 8]]
    with pytest.raises(ScheduleImportError, match="unknown relationship type 'PR_XX'"):
        read_xer(xer_file(tmp_path, tasks, [["12", "11", "PR_XX", 0]]))


def test_xer_in_cp1252(tmp_path):
    path = xer_file(tmp_path, [["11", "1", "TT_Task", "A1", "Façade", 8]], encoding="cp1252")
    assert read_xer(path).schedule.to_dict()["tasks"]["A1"]["label"] == "Façade"


def test_xer_keys_are_made_safe_and_unique(tmp_path):
    tasks = [
        ["11", "1", "TT_Task", "10 A", "One", 8],
        ["12", "1", "TT_Task", "10-A", "Two", 8],
        ["13", "1", "TT_Task", "max", "Three", 8],
        ["14", "1", "TT_Task", "duration", "Four", 8],
        ["15", "1", "TT_Task", "if", "Five", 8],
    ]
    schedule = read_xer(xer_file(tmp_path, tasks)).schedule
    assert schedule.task_names == ("a_10_A", "a_10_A_2", "a_max", "a_duration", "a_if")


# ---------------------------------------------------------------------------
# Cycles and links
# ---------------------------------------------------------------------------


def test_cycle_raises_the_normal_cycle_error(tmp_path):
    tasks = (
        xml_task(1, links=xml_link(3))
        + xml_task(2, links=xml_link(1))
        + xml_task(3, links=xml_link(2))
    )
    with pytest.raises(ScheduleError, match="circular links between tasks: t2 -> t3 -> t1 -> t2"):
        read_mspdi(xml_file(tmp_path, tasks))
    xer = [["11", "1", "TT_Task", "A1", "One", 8], ["12", "1", "TT_Task", "A2", "Two", 8]]
    with pytest.raises(ScheduleError, match="circular links"):
        read_xer(xer_file(tmp_path, xer, [["12", "11", "PR_FS", 0], ["11", "12", "PR_FS", 0]]))


def test_links_to_unknown_or_external_tasks_are_counted(tmp_path):
    external = (
        "<PredecessorLink><PredecessorUID>1</PredecessorUID><CrossProject>1</CrossProject>"
        "</PredecessorLink>"
    )
    tasks = xml_task(1) + xml_task(2, links=xml_link(99) + external)
    report = read_mspdi(xml_file(tmp_path, tasks, namespace=False)).report
    assert report.skipped_links == {"unknown task": 1, "other project": 1}
    assert report.links == 0


def test_xml_skipped_rows(tmp_path):
    tasks = (
        xml_task(1)
        + "<Task><UID>2</UID><IsNull>1</IsNull></Task>"
        + xml_task(3, extra="<Active>0</Active>")
        + xml_task(4, extra="<ExternalTask>1</ExternalTask>")
        + xml_task(5, "PT16H0M0S", extra="<Milestone>1</Milestone><FixedCost>1250</FixedCost>")
    )
    imported = read_mspdi(xml_file(tmp_path, tasks))
    assert imported.report.skipped_tasks == {"blank row": 1, "inactive": 1, "external": 1}
    d = imported.schedule.to_dict()["tasks"]
    assert list(d) == ["t1", "t5"]
    # a milestone has no duration; fixed costs are stored in hundredths
    assert d["t5"]["duration"] == 0
    assert d["t5"]["cost"] == {"fixed": 12.5}


# ---------------------------------------------------------------------------
# Several projects in one XER file
# ---------------------------------------------------------------------------


def test_xer_with_two_projects_needs_a_choice():
    with pytest.raises(ScheduleImportError, match="holds 2 projects") as info:
        read_xer(TWO_PROJECTS)
    assert "'SHED' (id 1)" in str(info.value)
    assert "'GARAGE' (id 2)" in str(info.value)
    assert "project=..." in str(info.value)  # the library message speaks of the argument
    assert info.value.projects == (("SHED", "1"), ("GARAGE", "2"))
    with pytest.raises(ScheduleImportError, match="no project 'BARN'") as info:
        read_xer(TWO_PROJECTS, project="BARN")
    assert info.value.projects == ()


def test_xer_with_two_projects_imports_the_chosen_one():
    garage = read_xer(TWO_PROJECTS, project="GARAGE")
    d = garage.schedule.to_dict()
    assert d["name"] == "GARAGE"
    assert d["start"] == dt.date(2027, 7, 5)
    assert d["tasks"] == {
        "G_10": {"label": "Garage slab", "duration": 5},
        "G_20": {
            "label": "Garage walls",
            "duration": 6,
            "after": [{"task": "G_10", "type": "FS", "lag": 1}],
        },
        "G_30": {
            "label": "Garage done",
            "duration": 0,
            "after": [{"task": "G_20", "type": "FS", "lag": 0}],
        },
    }
    # the link from the shed in the other project is not carried over
    assert garage.report.skipped_links == {"other project": 1}
    assert garage.schedule.critical_path().duration == pytest.approx(12)
    shed = read_xer(TWO_PROJECTS, project="1")
    assert shed.schedule.task_names == ("S_10", "S_20")


# ---------------------------------------------------------------------------
# The three point helper
# ---------------------------------------------------------------------------


def helper_schedule() -> Schedule:
    return Schedule.from_dict(
        {
            "name": "helper",
            "tasks": {
                "a": {"duration": 10},
                "b": {"duration": 4.5, "after": ["a"]},
                "c": {"duration": {"type": "uniform", "low": 1, "high": 3}, "after": ["a"]},
                "m": {"duration": 0, "after": ["b", "c"]},
            },
        }
    )


@pytest.mark.parametrize("kind", ["pert", "triangular"])
def test_with_uncertainty_applies_the_multiples(kind):
    schedule = helper_schedule()
    changed = schedule.with_uncertainty(low=0.8, mode=1.1, high=1.5, type=kind)
    d = changed.to_dict()["tasks"]
    assert d["a"]["duration"] == {"type": kind, "low": 8.0, "mode": 11.0, "high": 15.0}
    assert d["a"]["planned"] == 10
    assert d["b"]["duration"] == {"type": kind, "low": 3.6, "mode": 4.95, "high": 6.75}
    assert d["b"]["planned"] == 4.5
    # an existing distribution and a milestone are left as they are
    assert d["c"] == schedule.to_dict()["tasks"]["c"]
    assert d["m"] == schedule.to_dict()["tasks"]["m"]
    # the baseline keeps the original durations; the original schedule is unchanged
    assert changed.critical_path().duration == schedule.critical_path().duration
    assert schedule.to_dict()["tasks"]["a"] == {"duration": 10}


def test_with_uncertainty_defaults_and_task_filter():
    schedule = helper_schedule()
    d = schedule.with_uncertainty(tasks=["b"]).to_dict()["tasks"]
    assert d["a"] == {"duration": 10}
    assert d["b"]["duration"] == {"type": "pert", "low": 4.05, "mode": 4.5, "high": 5.85}
    assert schedule.with_uncertainty(tasks="a").to_dict()["tasks"]["b"]["duration"] == 4.5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"type": "normal"}, "type must be 'pert' or 'triangular'"),
        ({"low": 1.2}, "low <= mode <= high"),
        ({"low": 1, "mode": 1, "high": 1}, "low < high"),
        ({"high": -1}, "high must be a non-negative number"),
        ({"tasks": ["zz"]}, "'zz' is not a task"),
    ],
)
def test_with_uncertainty_errors(kwargs, match):
    with pytest.raises(ScheduleError, match=match):
        helper_schedule().with_uncertainty(**kwargs)


# ---------------------------------------------------------------------------
# From file to simulation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read", [lambda: read_mspdi(PLAN_XML), lambda: read_xer(PLAN_XER)])
def test_imported_plan_simulates(read):
    imported = read()
    schedule = imported.schedule.with_uncertainty()
    sim = schedule.simulate(n=2000, seed=3)
    assert sim.baseline.duration == pytest.approx(imported.schedule.critical_path().duration)
    assert sim.baseline.duration == pytest.approx(50)
    total = sim.result.values("duration")
    assert np.all(total >= 50 * 0.9 - 1e-9)
    assert total.mean() > 50  # right skewed multiples and merging paths
    # the milestone stays fixed
    milestone = next(k for k, v in schedule.labels().items() if v == "Inspection")
    assert np.all(sim.result.values(milestone) == 0)


def test_labels_appear_in_the_tables():
    imported = read_mspdi(PLAN_XML)
    sim = imported.schedule.with_uncertainty().simulate(n=500, seed=1)
    assert sim.tasks.columns[0] == "label"
    assert sim.tasks.loc["t7", "label"] == "Framing"
    gantt = sim.gantt()
    assert gantt.columns[0] == "label"
    assert list(gantt["label"]) == LABELS
    # without labels the tables have no label column
    plain = helper_schedule().simulate(n=200, seed=1)
    assert "label" not in plain.tasks.columns
    assert "label" not in plain.gantt().columns


@pytest.mark.parametrize("read", [lambda: read_mspdi(PLAN_XML), lambda: read_xer(PLAN_XER)])
def test_imported_schedule_round_trips_through_yaml(tmp_path, read):
    schedule = read().schedule.with_uncertainty()
    path = tmp_path / "schedule.yaml"
    schedule.to_yaml(path)
    again = Schedule.from_yaml(path)
    assert again.to_dict() == schedule.to_dict()
    assert yaml.safe_load(again.to_yaml()) == yaml.safe_load(path.read_text(encoding="utf-8"))
    assert again.critical_path().duration == pytest.approx(50)
