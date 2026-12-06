"""Test session setup: one OpenBLAS kernel on every machine.

OpenBLAS picks a kernel for the CPU when it loads, and kernels round differently. Forecasting
no longer depends on that (S11c: fixed starting points, tighter tolerances and tie margins;
tests/test_forecast_stability.py runs the example under every kernel without this pin), but
prediction still does: scikit-learn's neural network trains to slightly different weights, so
its cross validated error on examples/site_productivity moves by up to about 8e-4 relative
between kernels (6.4088 to 6.4136; the chosen method stays linear). That is more than the 1e-4
the documented command output allows and moves points of docs/images/model_comparison.svg by
more than the gallery's 0.5 tolerance. CI runners differ in whether they have AVX-512, so the
tests pin the AVX2 (Haswell) kernel, which every runner has, and the documented output and the
gallery are made with it (scripts/make_gallery.py pins it too). This runs before NumPy is first
imported. It changes nothing without AVX2, on other platforms, or with another BLAS.
"""

import os
import platform
import sys
from pathlib import Path


def _has_avx2() -> bool:
    cpuinfo = Path("/proc/cpuinfo")
    return cpuinfo.is_file() and " avx2" in cpuinfo.read_text(encoding="utf-8", errors="ignore")


if sys.platform == "linux" and platform.machine() == "x86_64" and _has_avx2():
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
