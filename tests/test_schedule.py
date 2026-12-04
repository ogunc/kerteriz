import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from kerteriz import CriticalPath, Result, Schedule, ScheduleError, ScheduleSimulation
from kerteriz.schedule import write_json_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "small_build" / "schedule.yaml"
SCHEMA = ROOT / "docs" / "schedule.schema.json"

SPEC = {
    "name": "small",
    "start": dt.date(2027, 1, 4),
    "calendar": {
        "working_days": ["mon", "tue", "wed", "thu", "fri"],
        "holidays": [dt.date(2027, 1, 1)],
    },
    "parameters": {"day_rate": 1200},
    "tasks": {
        "design": {
            "duration": {"type": "pert", "low": 8, "mode": 10, "high": 15},
            "planned": 10,
            "cost": {"fixed": 5000, "per_day": "day_rate"},
        },
        "permits": {"duration": 20, "after": ["design"]},
        "foundation": {
            "duration": {"type": "triangular", "low": 12, "mode": 15, "high": 25},
            "after": [{"task": "permits", "type": "FS", "lag": 2}],
        },
        "handover": {"duration": 0, "after": ["foundation"]},
    },
    "risks": [
        {
            "name": "heavy_rain",
            "probability": 0.3,
            "delay": {"type": "uniform", "low": 2, "high": 6},
            "cost": 4000,
            "affects": ["foundation"],
        }
    ],
    "correlations": {"pairs": [{"between": ["design", "foundation"], "value": 0.4}]},
}


def spec(**changes):
    d = yaml.safe_load(yaml.safe_dump(SPEC))  # deep copy
    for path, value in changes.items():
        keys = path.split("__")
        target = d
        for key in keys[:-1]:
            target = target[int(key)] if isinstance(target, list) else target[key]
        last = int(keys[-1]) if isinstance(target, list) else keys[-1]
        if value is None:
            del target[last]
        else:
            target[last] = value
    return d


def network(tasks, **extra):
    return Schedule.from_dict({"name": "net", "tasks": tasks, **extra})


# -- definition and validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"tasks__permits__after": ["nope"]}, "task 'permits': unknown predecessor 'nope'"),
        ({"tasks__permits__after": ["permits"]}, "task 'permits' is linked to itself"),
        (
            {"tasks__design__after": ["handover"]},
            "circular links between tasks: permits -> foundation -> handover -> design -> permits",
        ),
        (
            {"tasks__permits__after": [{"task": "design", "type": "XS"}]},
            "task 'permits': unknown link type 'XS' after 'design'",
        ),
        ({"tasks__permits__after": [{"task": "design", "gap": 1}]}, "unknown key.*'gap'"),
        ({"tasks__permits__after": [{"type": "FS"}]}, "task 'permits': a link needs 'task'"),
        ({"tasks__permits__after": [{"task": "design", "lag": "2"}]}, "lag after 'design'"),
        ({"tasks__permits__after": [3]}, "must be a task name or a dict"),
        ({"risks__0__affects": ["roof"]}, "risk 'heavy_rain': affects unknown task 'roof'"),
        ({"risks__0__probability": 1.2}, "risk 'heavy_rain': probability must be between 0 and 1"),
        ({"risks__0__probability": -0.1}, "probability must be between 0 and 1"),
        (
            {"correlations__pairs__0__between": ["design", "roof"]},
            "correlations: pair design-roof: 'roof' is not a task",
        ),
        (
            {"correlations__pairs__0__between": ["design", "permits"]},
            "task 'permits' has no duration distribution",
        ),
        ({"calendar__working_days": ["mon", "funday"]}, "invalid day name 'funday'"),
        ({"calendar__working_days": ["mon", "mon"]}, "day 'mon' is listed more than once"),
        ({"calendar__working_days": []}, "working_days"),
        ({"calendar__holidays": ["2027-02-30"]}, "invalid date '2027-02-30'"),
        ({"start": "next monday"}, "invalid date 'next monday'"),
        ({"start": 20270104}, "expected a date"),
        ({"tasks__design__colour": "red"}, "colour"),
        ({"tasks__permits__duration": -1}, "duration must not be negative"),
        ({"tasks__permits__duration": "2 * rate"}, "uses undefined name.*'rate'"),
        ({"tasks__permits__duration": "2 *"}, "invalid expression"),
        ({"tasks__permits__duration": {"type": "normal", "mean": 1}}, "task 'permits': duration"),
        ({"tasks__permits__planned": -2}, "planned must be a non-negative number"),
        ({"tasks__cost": {"duration": 1}}, "task name 'cost' is reserved"),
        ({"tasks__1st": {"duration": 1}}, "not a valid identifier"),
        ({"parameters__design": 3}, "used for both a parameter and a task"),
        ({"risks__0__name": "permits"}, "used for both a task and a risk"),
        ({"tasks__permits__cost": {"fixed": "x + 1"}}, "cost fixed uses undefined name"),
        ({"tasks__permits__cost": {"hourly": 3}}, "hourly"),
        ({"risks__0__delay": "day_rate"}, "risks.0.delay"),
        ({"tasks": {}}, "at least 1 item"),
    ],
)
def test_validation_errors(changes, match):
    with pytest.raises(ScheduleError, match=match):
        Schedule.from_dict(spec(**changes))


def test_duplicate_risk_names_and_yaml_errors(tmp_path):
    risks = SPEC["risks"] + SPEC["risks"]
    with pytest.raises(ScheduleError, match="risk name 'heavy_rain' is used more than once"):
        Schedule.from_dict(spec(risks=risks))
    path = tmp_path / "bad.yaml"
    path.write_text("name: x\nstart: 2027-02-30\ntasks: {a: {duration: 1}}\n", encoding="utf-8")
    with pytest.raises(ScheduleError, match="invalid date"):
        Schedule.from_yaml(path)
    path.write_text("name: x\nname: y\ntasks: {a: {duration: 1}}\n", encoding="utf-8")
    with pytest.raises(ScheduleError, match="duplicate key 'name'"):
        Schedule.from_yaml(path)
    with pytest.raises(ScheduleError, match="not found"):
        Schedule.from_yaml(tmp_path / "missing.yaml")


def test_yaml_round_trip(tmp_path):
    schedule = Schedule.from_dict(SPEC)
    assert schedule.to_dict() == SPEC
    path = tmp_path / "schedule.yaml"
    schedule.to_yaml(path)
    text = path.read_text(encoding="utf-8")
    assert "start: 2027-01-04" in text  # a date, not a quoted string
    assert Schedule.from_yaml(path).to_dict() == SPEC
    example = Schedule.from_yaml(EXAMPLE)
    assert example.to_dict() == yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    assert Schedule.from_dict(yaml.safe_load(example.to_yaml())).to_dict() == example.to_dict()
    # dates may also be given as ISO strings
    assert Schedule.from_dict(spec(start="2027-01-04")).start == dt.date(2027, 1, 4)


def test_schema_file_is_up_to_date(tmp_path):
    fresh = tmp_path / "schedule.schema.json"
    write_json_schema(fresh)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema == json.loads(fresh.read_text(encoding="utf-8")), (
        "docs/schedule.schema.json is out of date; regenerate it with "
        "kerteriz.schedule.write_json_schema"
    )
    assert {"tasks", "risks", "calendar", "correlations", "start"} <= set(schema["properties"])


def test_baseline_durations():
    schedule = Schedule.from_dict(
        spec(
            parameters={"day_rate": 1200, "rate": {"type": "uniform", "low": 1, "high": 3}},
            tasks__permits__duration="10 * rate",
        )
    )
    base = schedule.baseline_durations()
    assert base["design"] == 10  # planned
    assert base["permits"] == pytest.approx(20)  # expression at the parameter's mean
    assert base["foundation"] == pytest.approx((12 + 15 + 25) / 3)  # mean of the triangular
    assert base["handover"] == 0


# -- critical path -------------------------------------------------------------------------------

FS_NETWORK = {
    "a": {"duration": 3},
    "b": {"duration": 4, "after": ["a"]},
    "c": {"duration": 2, "after": ["a"]},
    "d": {"duration": 5, "after": ["b", "c"]},
    "e": {"duration": 1, "after": ["c"]},
    "f": {"duration": 2, "after": ["d", "e"]},
}


def check_table(cp, expected):
    columns = ["early_start", "early_finish", "late_start", "late_finish", "total_float"]
    for task, values in expected.items():
        got = cp.table.loc[task, columns].to_numpy(dtype=float)
        np.testing.assert_allclose(got, values, atol=1e-12, err_msg=task)


def test_critical_path_finish_to_start_by_hand():
    cp = network(FS_NETWORK).critical_path()
    assert isinstance(cp, CriticalPath)
    assert list(cp.table.columns) == [
        "duration",
        "early_start",
        "early_finish",
        "late_start",
        "late_finish",
        "total_float",
        "critical",
    ]
    # ES, EF, LS, LF, total float, worked by hand
    check_table(
        cp,
        {
            "a": [0, 3, 0, 3, 0],
            "b": [3, 7, 3, 7, 0],
            "c": [3, 5, 5, 7, 2],
            "d": [7, 12, 7, 12, 0],
            "e": [5, 6, 11, 12, 6],
            "f": [12, 14, 12, 14, 0],
        },
    )
    assert cp.table["duration"].tolist() == [3, 4, 2, 5, 1, 2]
    assert cp.table["critical"].tolist() == [True, True, False, True, False, True]
    assert cp.duration == 14
    assert cp.critical_tasks == ["a", "b", "d", "f"]
    assert cp.cost == 0 and cp.finish_date is None


def test_critical_path_with_all_link_types_and_lags_by_hand():
    cp = network(
        {
            "a": {"duration": 5},
            "b": {"duration": 4, "after": [{"task": "a", "type": "SS", "lag": 2}]},
            "c": {"duration": 2, "after": [{"task": "b", "type": "FF", "lag": 3}]},
            "d": {"duration": 3, "after": [{"task": "a", "type": "SF", "lag": 8}]},
            "e": {"duration": 1, "after": [{"task": "a", "type": "FS", "lag": -2}]},
            # an SF link that would start before the project start is held at 0
            "g": {"duration": 6, "after": [{"task": "a", "type": "SF", "lag": 1}]},
        }
    ).critical_path()
    # b starts 2 after a starts; c finishes 3 after b finishes; d finishes 8 after a starts;
    # e starts 2 before a finishes; backward: a's late finish is bounded by b (SS) to 5
    check_table(
        cp,
        {
            "a": [0, 5, 0, 5, 0],
            "b": [2, 6, 2, 6, 0],
            "c": [7, 9, 7, 9, 0],
            "d": [5, 8, 6, 9, 1],
            "e": [3, 4, 8, 9, 5],
            "g": [0, 6, 3, 9, 3],
        },
    )
    assert cp.duration == 9
    assert cp.critical_tasks == ["a", "b", "c"]


def test_critical_path_with_given_durations_and_costs():
    schedule = network(
        FS_NETWORK,
        parameters={"rate": {"type": "uniform", "low": 50, "high": 150}},
    )
    cp = schedule.critical_path({"e": 10})
    assert cp.duration == 3 + 2 + 10 + 2
    assert cp.critical_tasks == ["a", "c", "e", "f"]
    for bad, match in [
        ({"z": 1}, "'z' is not a task"),
        ({"a": -1}, "non-negative number"),
        ({"a": "3"}, "non-negative number"),
        ([1], "mapping"),
    ]:
        with pytest.raises(ScheduleError, match=match):
            schedule.critical_path(bad)
    costed = Schedule.from_dict(
        {
            "name": "c",
            "parameters": {"rate": {"type": "uniform", "low": 50, "high": 150}},
            "tasks": {
                "a": {"duration": 4, "cost": {"fixed": 1000, "per_day": "rate"}},
                "b": {
                    "duration": 2,
                    "after": ["a"],
                    "cost": {"fixed": {"type": "uniform", "low": 0, "high": 10}},
                },
            },
            "risks": [{"name": "r", "probability": 0.5, "cost": 999}],
        }
    )
    assert costed.critical_path().cost == pytest.approx(1000 + 100 * 4 + 5)


# -- calendar ------------------------------------------------------------------------------------


def test_calendar_skips_weekends_and_holidays():
    schedule = Schedule.from_dict(
        spec(start="2027-01-01", calendar={"holidays": ["2027-01-01", "2027-01-11"]})
    )
    # 2027-01-01 is a Friday and a holiday: working day 0 is Monday 4 January
    assert schedule.date_at(0) == dt.date(2027, 1, 4)
    assert schedule.date_at(4) == dt.date(2027, 1, 8)  # Friday
    assert schedule.date_at(5) == dt.date(2027, 1, 12)  # Monday 11 is a holiday
    assert schedule.date_at(4.2) == dt.date(2027, 1, 12)  # rounds up to the next working day
    assert schedule.date_at(3.0000000001) == dt.date(2027, 1, 7)  # rounding noise is whole
    # finish dates are the last day worked
    assert schedule.date_at(5, finish=True) == dt.date(2027, 1, 8)
    assert schedule.date_at(4.2, finish=True) == dt.date(2027, 1, 8)
    assert schedule.date_at(0, finish=True) == dt.date(2027, 1, 4)
    assert schedule.dates_at([0, 1, 9]) == [
        dt.date(2027, 1, 4),
        dt.date(2027, 1, 5),
        dt.date(2027, 1, 18),
    ]
    with pytest.raises(ScheduleError, match="not negative"):
        schedule.date_at(-1)


def test_calendar_with_other_working_days_and_without_start():
    six_days = Schedule.from_dict(
        spec(calendar={"working_days": ["mon", "tue", "wed", "thu", "fri", "sat"]})
    )
    assert six_days.date_at(5) == dt.date(2027, 1, 9)  # Saturday
    assert six_days.date_at(6) == dt.date(2027, 1, 11)
    plain = Schedule.from_dict(spec(start=None, calendar=None))
    assert plain.critical_path().finish_date is None
    with pytest.raises(ScheduleError, match="has no start date"):
        plain.date_at(3)
    sim = plain.simulate(n=200, seed=1)
    with pytest.raises(ScheduleError, match="has no start date"):
        sim.finish_date(80)
    assert "baseline_start_date" not in sim.gantt().columns


# -- simulation ----------------------------------------------------------------------------------


def test_serial_chain_of_normals_matches_the_analytical_sum():
    schedule = network(
        {
            "a": {"duration": {"type": "normal", "mean": 10, "std": 2}},
            "b": {"duration": {"type": "normal", "mean": 20, "std": 3}, "after": ["a"]},
            "c": {"duration": {"type": "normal", "mean": 5, "std": 1}, "after": ["b"]},
        }
    )
    total = schedule.simulate(n=20_000, seed=3).result.values("duration")
    assert total.mean() == pytest.approx(35, abs=0.01)
    assert total.std(ddof=1) == pytest.approx(np.sqrt(4 + 9 + 1), rel=0.01)


def test_parallel_paths_merge_bias_and_criticality():
    schedule = network(
        {
            "a": {"duration": {"type": "normal", "mean": 10, "std": 2}},
            "b": {"duration": {"type": "normal", "mean": 11, "std": 2.5}},
            "end": {"duration": 0, "after": ["a", "b"]},
        }
    )
    sim = schedule.simulate(n=20_000, seed=4)
    theta = np.sqrt(2**2 + 2.5**2)
    alpha = (10 - 11) / theta
    expected = (
        10 * stats.norm.cdf(alpha) + 11 * stats.norm.cdf(-alpha) + theta * stats.norm.pdf(alpha)
    )
    total = sim.result.values("duration")
    assert total.mean() == pytest.approx(expected, abs=0.03)
    assert sim.tasks.loc["a", "criticality"] == pytest.approx(stats.norm.cdf(alpha), abs=0.01)
    assert sim.tasks.loc["b", "criticality"] == pytest.approx(stats.norm.cdf(-alpha), abs=0.01)
    assert sim.tasks.loc["end", "criticality"] == 1
    # merge bias: the mean of the maximum is above the baseline, the maximum of the means
    assert sim.baseline.duration == 11
    assert total.mean() > sim.baseline.duration + 0.5
    assert sim.baseline_probability == pytest.approx(np.mean(total <= 11))
    assert sim.baseline_probability < 0.5


def test_risk_delay_occurrence_and_cost():
    schedule = network(
        {
            "a": {"duration": 10, "cost": {"fixed": 100}},
            "b": {"duration": 5, "after": ["a"]},
        },
        risks=[
            {
                "name": "rain",
                "probability": 0.3,
                "delay": {"type": "uniform", "low": 2, "high": 6},
                "cost": {"type": "uniform", "low": 1000, "high": 3000},
                "affects": ["a", "b"],
            },
            {"name": "never", "probability": 0, "delay": 50, "affects": ["a"]},
            {"name": "always", "probability": 1, "cost": 7, "affects": []},
        ],
    )
    sim = schedule.simulate(n=10_000, seed=5)
    samples = sim.result.samples
    assert samples["rain"].mean() == pytest.approx(0.3, abs=1e-3)  # Latin hypercube: exact
    assert set(samples["rain"].unique()) == {0, 1}
    assert samples["never"].sum() == 0 and samples["always"].all()
    # the same delay hits both affected tasks: two times probability times mean delay
    total = samples["duration"]
    assert total.mean() == pytest.approx(15 + 2 * 0.3 * 4, abs=0.02)
    np.testing.assert_allclose(samples["a"] - 10, samples["b"] - 5)
    assert (samples.loc[samples["rain"] == 0, "a"] == 10).all()
    occurred = samples["rain"] == 1
    assert samples.loc[occurred, "a"].between(12, 16).all()
    # cost: the task's fixed cost, the risk cost when it occurs, and the certain risk
    assert samples["cost"].mean() == pytest.approx(100 + 7 + 0.3 * 2000, rel=0.01)
    assert (samples.loc[~occurred, "cost"] == 107).all()
    assert samples.loc[occurred, "cost"].between(1107, 3107).all()


def test_task_cost_is_fixed_plus_per_day_times_duration():
    schedule = network(
        {
            "a": {
                "duration": {"type": "triangular", "low": 2, "mode": 4, "high": 9},
                "cost": {"fixed": 500, "per_day": "rate"},
            },
            "b": {
                "duration": "2 * rate / 100",
                "after": ["a"],
                "cost": {"fixed": {"type": "uniform", "low": 0, "high": 100}, "per_day": 10},
            },
        },
        parameters={"rate": {"type": "uniform", "low": 100, "high": 200}},
    )
    samples = schedule.simulate(n=5000, seed=6).result.samples
    np.testing.assert_allclose(samples["b"], 2 * samples["rate"] / 100)
    a_cost = 500 + samples["rate"] * samples["a"]
    b_fixed = samples["cost"] - a_cost - 10 * samples["b"]
    assert b_fixed.between(0, 100).all()
    assert b_fixed.mean() == pytest.approx(50, abs=0.5)


def test_correlated_durations_reach_the_target_and_widen_the_chain():
    tasks = {
        "a": {"duration": {"type": "triangular", "low": 5, "mode": 8, "high": 15}},
        "b": {"duration": {"type": "pert", "low": 10, "mode": 12, "high": 20}, "after": ["a"]},
    }
    correlated = network(tasks, correlations={"pairs": [{"between": ["a", "b"], "value": 0.6}]})
    independent = network(tasks)
    sim = correlated.simulate(n=10_000, seed=7)
    rho = sim.result.correlation(names=["a", "b"]).loc["a", "b"]
    assert rho == pytest.approx(0.6, abs=0.02)
    assert sim.result.info["correlation"]["names"] == ["a", "b"]
    plain = independent.simulate(n=10_000, seed=7).result.values("duration")
    joined = sim.result.values("duration")
    assert joined.mean() == pytest.approx(plain.mean(), rel=1e-3)
    assert joined.std() > 1.15 * plain.std()


def test_negative_durations_raise_naming_the_task():
    with pytest.raises(ScheduleError, match="task 'b': duration is negative"):
        network(
            {
                "a": {"duration": 3},
                "b": {"duration": {"type": "normal", "mean": 1, "std": 2}, "after": ["a"]},
            }
        ).simulate(n=1000, seed=1)
    with pytest.raises(ScheduleError, match="task 'a': duration is negative"):
        network(
            {"a": {"duration": 3}},
            risks=[{"name": "speedup", "probability": 0.5, "delay": -5, "affects": ["a"]}],
        ).simulate(n=100, seed=1)


def test_reproducible_seed_save_load_and_rerun(tmp_path):
    schedule = Schedule.from_yaml(EXAMPLE)
    a = schedule.simulate(n=2000, seed=11)
    b = schedule.simulate(n=2000, seed=11)
    pd.testing.assert_frame_equal(a.result.samples, b.result.samples)
    pd.testing.assert_frame_equal(a.tasks, b.tasks)
    assert a.result.seed == 11 and a.result.info["kind"] == "schedule"
    other = schedule.simulate(n=2000, seed=12)
    assert not other.result.samples["duration"].equals(a.result.samples["duration"])
    drawn = schedule.simulate(n=500)
    assert isinstance(drawn.result.seed, int) and drawn.result.seed >= 0
    again = schedule.simulate(n=500, seed=drawn.result.seed)
    pd.testing.assert_frame_equal(again.result.samples, drawn.result.samples)
    with pytest.raises(ValueError, match="seed"):
        schedule.simulate(seed=-1)
    with pytest.raises(ValueError, match="n must be"):
        schedule.simulate(n=0)
    with pytest.raises(ValueError, match="method"):
        schedule.simulate(method="sobol")

    folder = a.result.save(tmp_path / "run")
    assert (folder / "schedule.yaml").is_file() and not (folder / "model.yaml").exists()
    assert Schedule.from_yaml(folder / "schedule.yaml").to_dict() == schedule.to_dict()
    loaded = Result.load(folder)
    assert loaded.schedule is not None and loaded.info["start"] == "2027-03-01"
    pd.testing.assert_frame_equal(loaded.samples, a.result.samples)
    rerun = loaded.rerun()
    pd.testing.assert_frame_equal(rerun.samples, a.result.samples)
    pd.testing.assert_frame_equal(a.result.rerun().samples, a.result.samples)


def test_example_result_outputs_and_sensitivity():
    schedule = Schedule.from_yaml(EXAMPLE)
    assert 10 <= len(schedule.task_names) <= 14
    links = {
        (link.get("type", "FS") if isinstance(link, dict) else "FS")
        for task in schedule.to_dict()["tasks"].values()
        for link in task.get("after", [])
    }
    assert links == {"FS", "SS", "FF", "SF"}
    sim = schedule.simulate(n=5000, seed=1)
    assert isinstance(sim, ScheduleSimulation)
    result = sim.result
    assert result.output_names == ("duration", "cost")
    assert set(schedule.task_names) | {"heavy_rain", "late_windows", "steel_price"} == set(
        result.input_names
    )
    assert result.samples["heavy_rain"].mean() == pytest.approx(0.3, abs=1e-3)
    p = result.probability("duration <= 110 and cost <= 220000")
    assert 0 < p < 1
    assert p == pytest.approx(
        np.mean((result.values("duration") <= 110) & (result.values("cost") <= 220000))
    )
    summary = result.summary()
    assert summary.loc["duration", "mean"] > sim.baseline.duration  # merge bias and risks

    table = result.sensitivity("duration")
    ranked = table.dropna(subset=["contribution"])
    assert ranked["input"].iloc[0] == "foundation"
    assert (np.diff(ranked["contribution"]) <= 0).all()
    assert set(table.loc[table["note"].notna(), "input"]) == {"permits", "cleanup", "handover"}
    tornado = result.tornado("duration")
    assert tornado["input"].iloc[0] == "foundation"


def test_task_table_finish_dates_and_gantt():
    schedule = Schedule.from_yaml(EXAMPLE)
    sim = schedule.simulate(n=5000, seed=2)
    tasks = sim.tasks
    assert list(tasks.columns[:4]) == ["mean_duration", "criticality", "correlation", "cruciality"]
    assert {"start_p80", "finish_p90", "start_mean", "finish_mean"} <= set(tasks.columns)
    assert tasks.index[0] == "foundation"
    ranked = tasks["cruciality"].dropna()
    assert (np.diff(ranked) <= 0).all()
    np.testing.assert_allclose(tasks["cruciality"], tasks["criticality"] * tasks["correlation"])
    assert tasks.loc["design", "criticality"] == 1 and tasks.loc["cleanup", "criticality"] == 0
    assert 0.1 < tasks.loc["order_windows", "criticality"] < 0.5
    assert tasks.loc["design", "start_p90"] == 0
    duration = sim.result.values("duration")
    assert tasks.loc["handover", "finish_p80"] == pytest.approx(np.percentile(duration, 80))
    assert tasks.loc["design", "mean_duration"] == pytest.approx(10.5, abs=0.01)  # pert mean

    assert sim.baseline.duration == schedule.critical_path().duration
    assert sim.baseline_probability == pytest.approx(np.mean(duration <= sim.baseline.duration))
    finish = sim.finish_date(80)
    assert finish == schedule.date_at(np.percentile(duration, 80), finish=True)
    dates = sim.finish_dates()
    assert list(dates.index) == ["p10", "p50", "p80", "p90"]
    assert dates["p80"] == finish and list(dates) == sorted(dates)
    assert sim.finish_date(50) > sim.baseline.finish_date - dt.timedelta(days=30)

    gantt = sim.gantt(80)
    assert list(gantt.columns) == [
        "baseline_start",
        "baseline_finish",
        "p80_start",
        "p80_finish",
        "baseline_start_date",
        "baseline_finish_date",
        "p80_start_date",
        "p80_finish_date",
    ]
    base = sim.baseline.table
    assert gantt["baseline_start"].equals(base["early_start"])
    assert gantt.loc["handover", "p80_finish"] == pytest.approx(np.percentile(duration, 80))
    assert gantt.loc["handover", "p80_finish_date"] == finish
    assert gantt.loc["handover", "baseline_start_date"] == sim.baseline.finish_date
    assert gantt.loc["design", "baseline_start_date"] == dt.date(2027, 3, 1)
    assert (gantt["p80_finish"] >= gantt["baseline_finish"] - 1e-9).all()
    with pytest.raises(ValueError, match="percentile"):
        sim.gantt(120)
    assert "ScheduleSimulation" in repr(sim) and "Schedule(" in repr(schedule)
