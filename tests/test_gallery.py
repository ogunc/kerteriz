"""The chart gallery in docs/images is what scripts/make_gallery.py makes now.

Charts of fitted forecasting and prediction models move between library releases, so they
are compared only when the installed libraries are the versions in uv.lock (see
``locked_versions.py``); every other chart is always compared.
"""

import importlib.util
from pathlib import Path

import pytest

from locked_versions import matches_lock

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("SALib")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")


def _script():
    spec = importlib.util.spec_from_file_location(
        "make_gallery", ROOT / "scripts" / "make_gallery.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# charts drawn from fitted forecasting and prediction models
FITTED = {"forecast.svg", "forecast_holdout.svg", "importance.svg", "model_comparison.svg"}


# fitting the forecast and prediction models for their charts takes several seconds, so the
# default run checks the other charts and the slow run checks every one
@pytest.mark.slow
def test_gallery_is_up_to_date():
    stale = _script().stale()
    if not matches_lock():
        stale = [name for name in stale if name not in FITTED]
    assert stale == [], "run: uv run python scripts/make_gallery.py"


def test_gallery_without_fitted_models_is_up_to_date():
    names = [p.stem for p in (ROOT / "docs" / "images").glob("*.svg") if p.name not in FITTED]
    assert len(names) > 15
    assert _script().stale(names=names) == [], "run: uv run python scripts/make_gallery.py"


def test_gallery_images_are_in_the_docs():
    docs = (ROOT / "docs" / "reports.md").read_text(encoding="utf-8")
    for image in (ROOT / "docs" / "images").glob("*.svg"):
        assert f"images/{image.name}" in docs, image.name


def test_numbers_may_move_by_a_hair():
    same = _script().same
    assert same('<rect x="10.1" y="2"/>', '<rect x="10.2" y="2"/>')
    assert not same('<rect x="10.1" y="2"/>', '<rect x="12.1" y="2"/>')
    assert not same("<text>a</text>", "<text>b</text>")
    # the id prefix hashes the content, so it changes when a number does
    old = '<pattern id="kz14e16815h1"/><rect x="10.1" fill="url(#kz14e16815h1)"/>'
    new = '<pattern id="kz0aede76bh1"/><rect x="10.2" fill="url(#kz0aede76bh1)"/>'
    assert same(old, new)
    assert not same(old, new.replace("10.2", "12.2"))
    assert not same(old, new.replace("h1", "h2"))
    # a relative tolerance on top, for charts of fits that differ between processor kernels
    assert not same("<text>6.48</text>", "<text>6.51</text>", tolerance=0)
    assert same("<text>6.48</text>", "<text>6.51</text>", tolerance=0, relative=1e-2)
    assert not same("<text>6.48</text>", "<text>6.58</text>", tolerance=0, relative=1e-2)


def test_relative_tolerance_only_for_the_model_comparison():
    script = _script()
    assert script.RELATIVE_TOLERANCE == {"model_comparison": 1e-2}
    old, new = '<rect width="119.7"/>', '<rect width="120.3"/>'  # 0.6 apart
    assert script.same_chart("model_comparison", old, new)
    assert not script.same_chart("importance", old, new)
