# Distributions and sampling

All distributions live in `kerteriz.distributions` and are exported from `kerteriz`. Each one
wraps a `scipy.stats` distribution (`Metalog` is computed directly) and offers the same
methods:

- `ppf(u)`: inverse cdf, vectorized over NumPy arrays
- `cdf(x)`: cumulative distribution function, vectorized over NumPy arrays
- `mean()`, `std()`
- `support()`: the lowest and highest possible values, `-inf` or `inf` where unbounded
- `chart(compact=False, title=None)`: the shape of the distribution (see [Charts](#charts))
- `to_dict()`: plain dict form; `kerteriz.from_dict(d)` rebuilds the distribution

Invalid parameters raise `ValueError`.

`kerteriz.distribution_types()` lists the names accepted in `type`.
`kerteriz.distribution_catalog()` describes every type for someone choosing one: a one line
description, its parameters in order (name, description, `number`, `integer` or `list`,
whether required, the default and the bounds the constructor enforces), the rules that tie
parameters together (such as `low < high`), whether it takes truncation bounds, and a valid
example. The parameters are read from the constructors, so the catalog follows the classes.

## Distributions

| Distribution | Parameters | Dict form |
|---|---|---|
| `Normal` | `mean`, `std > 0` | `{"type": "normal", "mean": 10, "std": 2}` |
| `LogNormal` | `mu`, `sigma > 0` (of `log X`); or `LogNormal.from_mean_std(mean, std)` | `{"type": "lognormal", "mu": 0.5, "sigma": 0.4}` |
| `Uniform` | `low < high` | `{"type": "uniform", "low": 2, "high": 8}` |
| `Triangular` | `low <= mode <= high`, `low < high` | `{"type": "triangular", "low": 1, "mode": 3, "high": 8}` |
| `PERT` | `low <= mode <= high`, `shape > 0` (default 4) | `{"type": "pert", "low": 1, "mode": 3, "high": 8, "shape": 4}` |
| `Beta` | `a > 0`, `b > 0`, `low < high` (default 0, 1) | `{"type": "beta", "a": 2, "b": 5, "low": 0, "high": 1}` |
| `Gamma` | `shape > 0`, `scale > 0` | `{"type": "gamma", "shape": 3, "scale": 2}` |
| `Exponential` | `mean > 0` | `{"type": "exponential", "mean": 4}` |
| `Weibull` | `shape > 0`, `scale > 0` | `{"type": "weibull", "shape": 1.5, "scale": 2}` |
| `Discrete` | `values` (unique), `probabilities` (>= 0, sum to 1) | `{"type": "discrete", "values": [1, 2, 5], "probabilities": [0.2, 0.5, 0.3]}` |
| `Bernoulli` | `0 <= p <= 1` | `{"type": "bernoulli", "p": 0.3}` |
| `Binomial` | integer `n >= 0`, `0 <= p <= 1` | `{"type": "binomial", "n": 10, "p": 0.4}` |
| `Poisson` | `rate > 0` | `{"type": "poisson", "rate": 3.5}` |
| `NegativeBinomial` | `mean > 0`, `dispersion > 0` | `{"type": "negative_binomial", "mean": 2.5, "dispersion": 1.2}` |
| `Metalog` | 2 to 5 `coefficients`, optional `lower`, `upper` | `{"type": "metalog", "coefficients": [100, 15.9, 17.1]}` |

`PERT` is a beta distribution scaled to `[low, high]`; with `shape = 4` its mean is
`(low + 4*mode + high) / 6`.

### Negative binomial

`NegativeBinomial(mean, dispersion)` counts events like `Poisson`, but with more spread:
`variance = mean + mean**2 / dispersion`. A small `dispersion` means strong overdispersion; as
`dispersion` grows the distribution approaches a Poisson with the same mean. It wraps
`scipy.stats.nbinom` with `n = dispersion` and `p = dispersion / (dispersion + mean)`.

Counts such as delay days, defects or claims often vary more than a Poisson allows, because
the rate itself differs from case to case. A Poisson fitted to such data has the right mean but
too small a spread, and understates the risk.

### Metalog

`Metalog(coefficients, lower=None, upper=None)` is defined by its quantile function. With
`y` in (0, 1) and `L = ln(y / (1 - y))`:

```text
M(y) = a1 + a2*L + a3*(y - 0.5)*L + a4*(y - 0.5) + a5*(y - 0.5)**2
```

using as many terms as there are coefficients (2 to 5). The bounds choose the form:

| Bounds | `ppf(y)` | Support |
|---|---|---|
| none | `M(y)` | all numbers |
| `lower` | `lower + exp(M(y))` | above `lower` |
| `upper` | `upper - exp(-M(y))` | below `upper` |
| both | `(lower + upper*exp(M(y))) / (1 + exp(M(y)))` | between them |

- `ppf` is the closed form above. `cdf` inverts it numerically (vectorized bisection in
  `L`), and `pdf`/`logpdf` follow from its slope.
- `mean()` and `std()` are numerical integrals over the probability axis. With `lower` only
  the upper tail is exponential and can be too heavy for a moment to exist (the mean needs
  `a2 + a3/2 < 1`, the std `a2 + a3/2 < 0.5`); then the method returns `inf`. The same holds
  for the lower tail with `upper` only.
- Coefficients whose quantile function is not strictly increasing are infeasible and raise
  `ValueError`. The check runs on a fine grid of probabilities, from about `1e-26` to
  `1 - 1e-26`.
- `lower` and `upper` are the bounds of the metalog itself. Truncation is not supported for
  this type.

The metalog follows almost any shape of estimate, which makes it the family of choice for
expert percentiles that no classic family matches. `fit_percentiles(points, "metalog")`
builds one, see [fitting.md](fitting.md#estimates-that-no-classic-family-matches).

### Truncation

Every continuous distribution except `Metalog` takes optional keyword bounds `lower` and `upper`. Truncation is
applied through the cdf range, so `ppf` stays exact and every sample lies inside the bounds. The
bounds appear in the dict form only when set:

```python
from kerteriz import Normal

d = Normal(100, 15, lower=90)
d.to_dict()  # {"type": "normal", "mean": 100.0, "std": 15.0, "lower": 90.0}
d.mean()  # computed numerically for truncated distributions
```

### Charts

`d.chart()` draws the shape of a distribution as a `kerteriz.charts.Chart` (SVG text, see
[reports.md](reports.md)): the density curve of a continuous type, or a bar per value with its
probability for a discrete one, with dashed markers at the 5th, 50th and 95th percentiles.
The curve covers the support where it is finite and the 0.1 to 99.9 percentiles otherwise; it
comes from differences of the cdf, so truncated distributions and the metalog are drawn the
same way. An empirical or discrete distribution with more than 200 distinct values is shown as
40 bins. `chart.data` holds the points drawn (`x` with `density` or `probability`) and, in its
`attrs`, the percentiles, the mean and the std.

`d.chart(compact=True)` gives a small figure (240 by 110 pixels) without title and axis
titles, for a form; the web app shows it next to each distribution input. Its SVG title and
description still name the distribution and its numbers.

```python
from kerteriz import PERT

PERT(10, 20, 40).chart().save("pert.svg")
```

## Sampling

`sample(inputs, n, method="lhs", seed=None)` takes a dict of name to distribution and returns a
dict of name to a 1D NumPy array of length `n`.

- `method="lhs"`: Latin hypercube (`scipy.stats.qmc.LatinHypercube`). Each of the `n` equal
  probability bins of every input holds exactly one sample.
- `method="mc"`: independent uniforms from `numpy.random.default_rng(seed)`.

Both methods draw an `(n, d)` uniform matrix and push each column through the matching input's
`ppf`. Columns follow the dict order. The same seed, method and inputs always give the same
output. Inputs are independent; correlated inputs come in a later slice.

```python
import numpy as np
from kerteriz import Normal, PERT, sample

inputs = {
    "units": Normal(1000, 150),
    "unit_margin": PERT(2, 4, 9),
}
draws = sample(inputs, 10_000, method="lhs", seed=42)
profit = draws["units"] * draws["unit_margin"]
print(np.percentile(profit, [10, 50, 90]))
```
