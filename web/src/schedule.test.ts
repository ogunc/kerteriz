import { describe, expect, it } from "vitest";
import { EngineError, type CommandDocument } from "./engine/engine";
import {
  baselineSentence,
  byCriticality,
  durationText,
  percentileKeys,
  PLAN_START,
  planHeadline,
  planOf,
  planReducer,
  planStatusText,
  scheduleFileName,
  share,
  simulatedOf,
  whyNoCost,
  type PlanState,
} from "./schedule";

const SCHEDULE: CommandDocument = {
  command: "schedule",
  warnings: [],
  file: null,
  name: "small_build",
  baseline: {
    duration: 104.49999999999999,
    finish_date: "2027-07-26",
    cost: 213400,
    critical_tasks: ["design", "permits", "handover"],
    table: [
      {
        task: "design",
        duration: 10,
        early_start: 0,
        early_finish: 10,
        late_start: 0,
        late_finish: 10,
        total_float: 0,
        critical: true,
      },
      {
        task: "order_windows",
        duration: 58.26,
        early_start: 10,
        early_finish: 68.26,
        late_start: 18.24,
        late_finish: 76.5,
        total_float: 8.24,
        critical: false,
      },
      {
        task: "handover",
        duration: 0,
        early_start: 104.5,
        early_finish: 104.5,
        late_start: 104.5,
        late_finish: 104.5,
        total_float: 0,
        critical: true,
      },
    ],
  },
};

const CHART: CommandDocument = {
  command: "chart",
  warnings: [],
  kind: "plan",
  svg: "<svg>plan</svg>",
  data: [
    { task: "design", start_date: "2027-03-01", finish_date: "2027-03-12" },
    { task: "order_windows", start_date: "2027-03-15", finish_date: "2027-06-04" },
    { task: "handover", start_date: "2027-07-26", finish_date: "2027-07-26" },
  ],
};

const plan = planOf("name: small_build\ntasks: {}\n", SCHEDULE, CHART);

describe("the plan", () => {
  it("reads the numbers, the critical path, the table and the chart", () => {
    expect(plan.name).toBe("small_build");
    expect(plan.duration).toBeCloseTo(104.5);
    expect(plan.finishDate).toBe("2027-07-26");
    expect(plan.criticalTasks).toEqual(["design", "permits", "handover"]);
    expect(plan.rows).toHaveLength(3);
    expect(plan.rows[1]).toMatchObject({
      task: "order_windows",
      totalFloat: 8.24,
      critical: false,
      startDate: "2027-03-15",
      finishDate: "2027-06-04",
      label: "",
    });
    expect(plan.chart).toBe("<svg>plan</svg>");
  });

  it("has no dates without a start date", () => {
    const undated = planOf(
      "",
      { ...SCHEDULE, baseline: { ...(SCHEDULE.baseline as object), finish_date: null } },
      { ...CHART, data: [{ task: "design" }] },
    );
    expect(undated.finishDate).toBeUndefined();
    expect(undated.rows[0]?.startDate).toBeUndefined();
    expect(durationText(undated)).toBe("104.5 working days");
  });

  it("says the duration, the finish and the critical path in one line", () => {
    expect(durationText(plan)).toBe("104.5 working days, finish 2027-07-26");
    expect(planHeadline(plan)).toBe(
      "Plan of small_build without uncertainty: 104.5 working days, finish 2027-07-26. " +
        "Critical path: design, permits, handover.",
    );
  });
});

describe("the plan state", () => {
  it("keeps the last valid plan while the text is not valid", () => {
    let state: PlanState = PLAN_START;
    expect(planStatusText(state)).toBe("Checking the schedule…");
    state = planReducer(state, { type: "planned", plan });
    expect(state.check.state).toBe("valid");
    expect(planStatusText(state)).toBe("Valid schedule small_build: 3 tasks, 3 critical tasks.");
    state = planReducer(state, { type: "edited" });
    expect(state.pending).toBe(true);
    const error = new EngineError(
      "InvalidInput",
      "task 'permits': unknown predecessor 'desing' (line 9)",
    );
    state = planReducer(state, { type: "failed", error });
    expect(state.plan).toBe(plan);
    expect(state.pending).toBe(false);
    expect(state.answers).toBe(2);
    expect(state.check).toMatchObject({ state: "invalid", type: "InvalidInput", line: 9 });
    expect(planStatusText(state)).toBe(
      "Not valid. InvalidInput: task 'permits': unknown predecessor 'desing' (line 9). " +
        "The plan shown is of the last valid text.",
    );
  });

  it("has no plan to keep when the first text is not valid", () => {
    const state = planReducer(PLAN_START, { type: "failed", error: new Error("broken") });
    expect(state.plan).toBeUndefined();
    expect(planStatusText(state)).toBe("Not valid. Error: broken");
  });

  it("marks only the first edit after an answer", () => {
    const answered = planReducer(PLAN_START, { type: "planned", plan });
    const edited = planReducer(answered, { type: "edited" });
    expect(planReducer(edited, { type: "edited" })).toBe(edited);
  });
});

const SIMULATED: CommandDocument = {
  ...SCHEDULE,
  simulation: {
    run: { n: 10000, seed: 1, method: "lhs" },
    duration: { p50: 108.1, p10: 100.8, p90: 117.5, p80: 114.1 },
    finish_dates: { p10: "2027-07-20", p50: "2027-07-30", p80: "2027-08-09", p90: "2027-08-12" },
    baseline_probability: 0.27,
    tasks: [
      {
        task: "windows",
        mean_duration: 4.3,
        criticality: 0.221,
        cruciality: 0.004,
        finish_p50: 80,
        finish_p80: 86.6,
      },
      {
        task: "design",
        mean_duration: 10.5,
        criticality: 1,
        cruciality: 0.194,
        finish_p50: 10.4,
        finish_p80: 11.6,
      },
      {
        task: "permits",
        mean_duration: 20,
        criticality: 0.783,
        cruciality: null,
        finish_p50: 30.4,
        finish_p80: 31.6,
      },
    ],
  },
};

describe("the simulation", () => {
  const simulated = simulatedOf("text", SIMULATED);

  it("reads the percentiles, the dates and the tasks", () => {
    expect(simulated.n).toBe(10000);
    expect(simulated.seed).toBe(1);
    expect(percentileKeys(simulated)).toEqual(["p10", "p50", "p80", "p90"]);
    expect(simulated.durations.p80).toBe(114.1);
    expect(simulated.finishDates?.p80).toBe("2027-08-09");
    expect(simulated.baselineDuration).toBeCloseTo(104.5);
    expect(simulated.tasks[2]?.cruciality).toBeNaN();
  });

  it("orders the tasks by criticality", () => {
    expect(byCriticality(simulated.tasks).map((t) => t.task)).toEqual([
      "design",
      "permits",
      "windows",
    ]);
  });

  it("says the chance of finishing within the plan", () => {
    expect(share(0.2705)).toBe("27.1 %");
    expect(share(NaN)).toBe("n/a");
    expect(baselineSentence(simulated)).toBe(
      "The chance of finishing within the plan's 104.5 working days is 27.0 %.",
    );
  });

  it("has no finish dates without a start date", () => {
    const undated = simulatedOf("", {
      ...SIMULATED,
      simulation: { ...(SIMULATED.simulation as object), finish_dates: null },
    });
    expect(undated.finishDates).toBeUndefined();
  });
});

describe("the cost section", () => {
  it("shows a cost that varies", () => {
    expect(whyNoCost({ variable: "cost", mean: 218000, std: 9700 })).toBeUndefined();
  });

  it("says why a schedule without costs has no cost distribution", () => {
    expect(whyNoCost({ variable: "cost", mean: 0, std: 0 })).toMatch(/has no costs/);
    expect(whyNoCost(undefined)).toMatch(/no cost column/);
  });

  it("says why a fixed cost has no distribution", () => {
    expect(whyNoCost({ variable: "cost", mean: 5000, std: 0 })).toBe(
      "The cost is 5000 in every sample: no cost depends on an uncertain duration, parameter " +
        "or risk, so it has no distribution.",
    );
  });
});

describe("file names", () => {
  it("names a download after the schedule", () => {
    expect(scheduleFileName("small_build", "plan", "svg")).toBe("small_build-plan.svg");
    expect(scheduleFileName("", "plan", "svg")).toBe("schedule-plan.svg");
    expect(scheduleFileName("my plan/2", "report", "html")).toBe("my-plan-2-report.html");
  });
});
