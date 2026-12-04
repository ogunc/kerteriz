# Distributions and sampling

All distributions live in `kerteriz.distributions` and are exported from `kerteriz`. Each one
wraps a `scipy.stats` distribution and offers the same methods:

- `ppf(u)`: inverse cdf, vectorized over NumPy arrays
- `cdf(x)`: cumulative distribution function, vectorized over NumPy arrays
- `mean()`, `std()`
- `to_dict()`: plain dict form; `kerteriz.from_dict(d)` rebuilds the distribution

Invalid parameters raise `ValueError`.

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

`PERT` is a beta distribution scaled to `[low, high]`; with `shape = 4` its mean is
`(low + 4*mode + high) / 6`.

### Truncation

Every continuous distribution takes optional keyword bounds `lower` and `upper`. Truncation is
applied through the cdf range, so `ppf` stays exact and every sample lies inside the bounds. The
bounds appear in the dict form only when set:

```python
from kerteriz import Normal

d = Normal(100, 15, lower=90)
d.to_dict()  # {"type": "normal", "mean": 100.0, "std": 15.0, "lower": 90.0}
d.mean()     # computed numerically for truncated distributions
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
