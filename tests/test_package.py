import importlib
import subprocess
import sys

import pytest

import kerteriz
from platforms import needs_native


@needs_native
def test_import_does_not_load_heavy_modules():
    code = (
        "import sys, kerteriz; "
        "print(sorted(m for m in ('numpy', 'pandas', 'scipy', 'pydantic') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_every_public_name_resolves_to_its_module_object():
    assert set(kerteriz.__all__) == set(kerteriz._LAZY) | {"__version__"}
    for name, module in kerteriz._LAZY.items():
        assert getattr(kerteriz, name) is getattr(importlib.import_module(module), name)


def test_from_import_and_dir():
    from kerteriz import Model, simulate

    assert Model.__name__ == "Model" and callable(simulate)
    assert {"Model", "simulate", "__version__"} <= set(dir(kerteriz))


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nothing_here'"):
        kerteriz.nothing_here  # noqa: B018
