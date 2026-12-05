"""The chart gallery in docs/images is what scripts/make_gallery.py makes now."""

import importlib.util
from pathlib import Path

import pytest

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


def test_gallery_is_up_to_date():
    assert _script().stale() == [], "run: uv run python scripts/make_gallery.py"


def test_gallery_images_are_in_the_docs():
    docs = (ROOT / "docs" / "reports.md").read_text(encoding="utf-8")
    for image in (ROOT / "docs" / "images").glob("*.svg"):
        assert f"images/{image.name}" in docs, image.name


def test_numbers_may_move_by_a_hair():
    same = _script().same
    assert same('<rect x="10.1" y="2"/>', '<rect x="10.2" y="2"/>')
    assert not same('<rect x="10.1" y="2"/>', '<rect x="12.1" y="2"/>')
    assert not same("<text>a</text>", "<text>b</text>")
