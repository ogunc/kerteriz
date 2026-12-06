"""Test session setup.

No OpenBLAS kernel is pinned: tests run with the kernel OpenBLAS picks for the processor.
Kernels round differently, which matters for two fitted models in the examples:

- forecasting (examples/monthly_demand) chooses the same method and model form under every
  kernel (S11c; tests/test_forecast_stability.py runs it under each kernel the processor
  supports), and its forecasts agree to about 1e-5 relative;
- prediction (examples/site_productivity) trains scikit-learn's neural network to slightly
  different weights, so its cross validated error moves by up to about 1e-3 relative; the
  chosen method stays linear. The documented ``predict`` output (tests/test_docs_cli.py) and
  docs/images/model_comparison.svg (scripts/make_gallery.py) are therefore compared with a
  looser tolerance than other output.
"""
