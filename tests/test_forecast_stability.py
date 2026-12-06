"""The automatic forecast choice does not depend on the processor or on tiny numeric noise.

On examples/monthly_demand the ETS(A,A,A) fit to the training part has two local optima, and
statsmodels' own starting point lies between them, so before the fixed starting points in
kerteriz.forecasting the AVX-512 and AVX2 kernels of OpenBLAS chose different methods.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from kerteriz import forecast  # noqa: E402
from kerteriz import forecasting as fc  # noqa: E402
from platforms import needs_native  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMAND = ROOT / "examples" / "monthly_demand" / "data.csv"

# Forecasts of the same model agree to about 1e-5 relative across kernels (the optimizer stops
# within its tolerance of a flat optimum, along a path that depends on the kernel's rounding);
# measured at most 1.1e-5 over five kernels, so the check allows ten times that.
FORECAST_RTOL = 1e-4

# OpenBLAS kernels to try, with the processor flags (as /proc/cpuinfo names them) each needs:
# a kernel forced with OPENBLAS_CORETYPE is used even when the processor lacks its
# instructions, which kills the process, so only the ones the processor supports are tried.
# A run reports the kernel it actually used, and duplicates are dropped.
KERNELS = {
    "Prescott": ("pni",),
    "Nehalem": ("sse4_2",),
    "Sandybridge": ("avx",),
    "Haswell": ("avx2", "fma"),
    "SkylakeX": ("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"),
}


def _supported_kernels() -> tuple[str | None, ...]:
    """The kernels in KERNELS this processor can run, or ``(None,)`` (OpenBLAS's own choice)
    off Linux on x86-64."""
    cpuinfo = Path("/proc/cpuinfo")
    if sys.platform != "linux" or platform.machine() != "x86_64" or not cpuinfo.is_file():
        return (None,)
    flags: set[str] = set()
    for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    found = tuple(k for k, needs in KERNELS.items() if flags.issuperset(needs))
    return found or (None,)


RUN = """
import json, warnings
warnings.simplefilter("ignore")
import pandas as pd
from kerteriz import forecast
try:
    import threadpoolctl
    kernel = next(
        (i.get("architecture") for i in threadpoolctl.threadpool_info() if i.get("architecture")),
        "default",
    )
except ImportError:
    kernel = "default"
f = forecast(pd.read_csv(DATA), "demand", "month", horizon=6, seed=7)
print(json.dumps({"kernel": kernel, "chosen": f.chosen, "model": f.model,
                  "mean": f.table["mean"].tolist()}))
"""


@pytest.fixture(scope="module")
def demand():
    return pd.read_csv(DEMAND)


@pytest.fixture(scope="module")
def walk():
    """A short series without a season, quick to fit: three ETS forms and six ARIMA orders."""
    rng = np.random.default_rng(5)
    return pd.DataFrame({"v": 50 + np.cumsum(rng.normal(size=40))})


@pytest.fixture(scope="module")
def reference(demand):
    return forecast(demand, "demand", "month", horizon=6, seed=7)


def _run_under(kernel: str | None) -> dict:
    env = dict(os.environ)
    env.pop("OPENBLAS_CORETYPE", None)  # tests/conftest.py pins one; here each run sets its own
    if kernel is not None:
        env["OPENBLAS_CORETYPE"] = kernel
    code = f"DATA = {str(DEMAND)!r}\n{RUN}"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


# one subprocess per kernel, each fitting the example: about 30 seconds and no cheap version
@pytest.mark.slow
@needs_native
def test_same_choice_under_every_kernel():
    runs: dict[str, dict] = {}
    for kernel in _supported_kernels():
        run = _run_under(kernel)
        runs.setdefault(run["kernel"], run)
    first = next(iter(runs.values()))
    for kernel, run in runs.items():
        assert (run["chosen"], run["model"]) == (first["chosen"], first["model"]), kernel
        np.testing.assert_allclose(run["mean"], first["mean"], rtol=FORECAST_RTOL, err_msg=kernel)
    assert first["chosen"] == "ets" and first["model"] == "ETS(A,A,A)"


@pytest.mark.parametrize(
    "count", [3, pytest.param(20, marks=pytest.mark.slow)], ids=lambda n: f"{n} perturbations"
)
def test_tiny_perturbations_do_not_change_the_choice(demand, reference, count):
    for seed in range(count):
        rng = np.random.default_rng(seed)
        noisy = demand.copy()
        noisy["demand"] = demand["demand"] * (1 + 1e-12 * rng.standard_normal(len(demand)))
        f = forecast(noisy, "demand", "month", horizon=6, seed=7)
        assert (f.chosen, f.model) == (reference.chosen, reference.model), seed


def _not_used(y, season, spec=None):
    raise fc._Skip("not used in this test")


def test_near_tie_goes_to_the_simpler_method(monkeypatch):
    # drift's slope over the fitted part is tiny, so drift and naive forecast almost the same
    # values; the holdout lies a little above the last value, so drift scores a hair better
    monkeypatch.setitem(fc._FITTERS, "ets", _not_used)
    monkeypatch.setitem(fc._FITTERS, "arima", _not_used)
    rng = np.random.default_rng(3)
    train = 100 + rng.normal(0, 1, 40)
    train[-1] = train[0] + 1e-6  # slope 1e-6 / 39
    series = pd.DataFrame({"v": np.r_[train, train[-1] + np.array([0.5, -0.4, 0.3, 0.6])]})
    f = forecast(series, "v", horizon=4, holdout=4, seed=1)
    acc = f.accuracy
    assert acc.loc["drift", "mase"] < acc.loc["naive", "mase"]
    assert acc.loc["drift", "mase"] > acc.loc["naive", "mase"] * (1 - fc.HOLDOUT_TIE_MARGIN)
    assert f.chosen == "naive"
    assert bool(acc.loc["drift", "near_tie"]) and not bool(acc.loc["naive", "near_tie"])
    assert "near tie with drift" in f.text()
    assert "settled by preferring the simpler method" in f.text()


def test_clear_winner_has_no_near_tie(reference):
    assert not reference.accuracy["near_tie"].any()
    assert "near tie" not in reference.text()


def test_aic_tie_prefers_fewer_parameters():
    candidates = [("bigger", 100.0, 5), ("smaller", 100.0 + fc.AIC_TIE_MARGIN / 2, 3)]
    assert fc._pick(candidates) == "smaller"
    candidates = [("bigger", 100.0, 5), ("smaller", 100.0 + 2 * fc.AIC_TIE_MARGIN, 3)]
    assert fc._pick(candidates) == "bigger"
    assert fc._pick([("first", 7.0, 2), ("second", 7.0, 2)]) == "first"


def _never_converges(fit_function, calls):
    def fit(self, *args, **kwargs):
        calls.append(kwargs.get("start_params"))
        result = fit_function(self, *args, **kwargs)
        result.mle_retvals["converged"] = False
        return result

    return fit


@pytest.mark.slow
def test_ets_that_never_converges_is_retried_then_skipped(demand, monkeypatch):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    calls: list = []
    monkeypatch.setattr(ETSModel, "fit", _never_converges(ETSModel.fit, calls))
    f = forecast(demand, "demand", "month", horizon=6, seed=7)
    row = f.accuracy.loc["ets"]
    assert row["skipped"].startswith("fit failed: ETS(A,N,N) did not converge from any of 3")
    assert f.chosen != "ets"
    # every form, from every start, at the tight and then the default tolerance
    assert len(calls) == 6 * len(fc.ETS_STARTS) * 2
    assert "Skipped ets: fit failed" in f.text()


@pytest.mark.slow
def test_arima_that_never_converges_is_retried_then_skipped(demand, monkeypatch):
    from statsmodels.tsa.arima.model import ARIMA

    calls: list = []
    monkeypatch.setattr(ARIMA, "fit", _never_converges(ARIMA.fit, calls))
    f = forecast(demand, "demand", "month", horizon=6, seed=7)
    assert "did not converge from 2 starting points" in f.accuracy.loc["arima", "skipped"]
    # 12 orders, each from 2 starts at 2 tolerances; the second start has zero AR and MA terms
    assert len(calls) == 12 * 4
    assert calls[0] is None and calls[2] is not None


def test_ets_that_never_converges_is_retried_then_skipped_quick(walk, monkeypatch):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    calls: list = []
    monkeypatch.setattr(ETSModel, "fit", _never_converges(ETSModel.fit, calls))
    f = forecast(walk, "v", horizon=4, seed=7)
    row = f.accuracy.loc["ets"]
    assert row["skipped"].startswith("fit failed: ETS(A,N,N) did not converge from any of 3")
    assert f.chosen != "ets"
    # three forms without a season, from every start, at the tight and then the default tolerance
    assert len(calls) == 3 * len(fc.ETS_STARTS) * 2
    assert "Skipped ets: fit failed" in f.text()


def test_arima_that_never_converges_is_retried_then_skipped_quick(walk, monkeypatch):
    from statsmodels.tsa.arima.model import ARIMA

    calls: list = []
    monkeypatch.setattr(ARIMA, "fit", _never_converges(ARIMA.fit, calls))
    f = forecast(walk, "v", horizon=4, seed=7)
    assert "did not converge from 2 starting points" in f.accuracy.loc["arima", "skipped"]
    # 6 orders without a season, each from 2 starts at 2 tolerances
    assert len(calls) == len(fc.ARIMA_PQ) * 4
    assert calls[0] is None and calls[2] is not None


def _first_attempt_fails(monkeypatch):
    from statsmodels.tsa.arima.model import ARIMA

    original = ARIMA.fit
    seen: set[int] = set()

    def first_attempt_fails(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if id(self) not in seen:  # the first fit of each model does not converge
            seen.add(id(self))
            result.mle_retvals["converged"] = False
        return result

    monkeypatch.setattr(ARIMA, "fit", first_attempt_fails)


def test_retry_that_converges_is_used_quick(walk, monkeypatch):
    expected = forecast(walk, "v", horizon=4, seed=7).accuracy.loc["arima", "model"]
    _first_attempt_fails(monkeypatch)
    f = forecast(walk, "v", horizon=4, seed=7)
    assert f.accuracy.loc["arima", "skipped"] == ""
    assert f.accuracy.loc["arima", "model"] == expected


@pytest.mark.slow
def test_retry_that_converges_is_used(demand, monkeypatch):
    _first_attempt_fails(monkeypatch)
    f = forecast(demand, "demand", "month", horizon=6, seed=7)
    assert f.accuracy.loc["arima", "skipped"] == ""
    assert f.accuracy.loc["arima", "model"] == "ARIMA(1,0,0)(0,1,1)[12] with drift"
