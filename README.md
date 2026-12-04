<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/kerteriz-banner-dark.svg">
    <img alt="kerteriz" src="assets/brand/kerteriz-banner.svg" width="720">
  </picture>
</p>

kerteriz is a headless, scriptable toolkit for risk and decision analysis under uncertainty,
aimed at a general audience. It reads data straight from files such as CSV and Parquet, describes
models as plain declarative text, and runs them from Python, so analyses can be read, diffed,
audited, reproduced and built by people and AI agents alike.

## Principles

- **No spreadsheet dependency.** Data comes straight from CSV, Parquet and similar sources.
  Spreadsheet files are only one optional import format, added late.
- **Declarative models.** Models are text (YAML or Python), so they can be read, diffed, audited
  and built by AI agents.
- **Library first.** The core is a Python library. CLI, MCP server and web UI are thin layers on
  top, added in later slices.
- **Built on open source.** Uses existing libraries (NumPy, SciPy, SALib, pymoo, statsmodels,
  scikit-learn, networkx) instead of rewriting algorithms.
- **Reproducible.** Seed, model file and results are stored together.
- **Vendor neutral.** No commercial product names or their function names anywhere in the repo.

## Quick example

```python
import numpy as np
from kerteriz import Normal, Triangular, sample

inputs = {
    "materials": Normal(120, 15),
    "labour": Triangular(60, 80, 130),
}
draws = sample(inputs, 10_000, method="lhs", seed=42)
total = draws["materials"] + draws["labour"]

p10, p50, p90 = np.percentile(total, [10, 50, 90])
print(f"P10 {p10:.1f}  P50 {p50:.1f}  P90 {p90:.1f}")
```

See [docs/distributions.md](docs/distributions.md) for all distributions and sampling options.

**Status: early development**

See [ROADMAP.md](ROADMAP.md) for planned work and progress.

## License

Apache-2.0. See [LICENSE](LICENSE).
