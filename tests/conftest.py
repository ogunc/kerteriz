"""Test session setup: one OpenBLAS kernel on every machine.

OpenBLAS picks a kernel for the CPU when it loads, and the rounding differences between kernels
can tip which fitted model wins: on the monthly_demand example the AVX-512 kernel picks ARIMA
and the AVX2 kernel picks ETS. CI runners differ in whether they have AVX-512, so the tests pin
the AVX2 (Haswell) kernel, which every runner has, and the documented forecast output and the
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
