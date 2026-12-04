# Correlated inputs

Inputs are independent unless the model says otherwise. A `correlations` section states how
strongly pairs of inputs move together; sampling honours it while keeping every input's own
distribution exact.

```yaml
correlations:
  method: iman_conover          # or gaussian_copula, t_copula
  df: 5                         # t_copula only
  adjust: false                 # true: replace an invalid matrix by the nearest valid one
  pairs:
    - {between: [labour, material], value: 0.6}
    - {between: [labour, delay], value: 0.3}
```

## Rank correlation

A rank correlation (Spearman's rho) compares the order of values rather than the values
themselves: replace each sample of an input by its rank (1 for the smallest, n for the largest)
and take the ordinary correlation of the ranks. It runs from -1 to 1. At 1 the largest labour
cost always comes with the largest material cost; at 0 the order of one says nothing about the
other; at -1 the order is reversed. Because only ranks matter, it means the same for any pair of
distributions, skewed or bounded, and it does not change when a value is transformed by an
increasing function. Pairs not listed are 0.

## How sampling works

Each input is first sampled on its own, exactly as without correlations (Latin hypercube or
Monte Carlo). Then the columns of the correlated inputs are reordered so that their ranks follow
the ranks of a dependence sample. Reordering never changes the values, so:

- every input keeps its distribution exactly, and with `method="lhs"` every input still has
  one sample in each of its `n` equal probability bins;
- inputs not named in any pair are left untouched: their columns are identical to a run without
  correlations with the same seed;
- the same seed gives the same result.

The dependence sample works with normal (or t) scores. For normal scores, a Pearson correlation
`r` gives a rank correlation of `6 / pi * arcsin(r / 2)`, so every stated Spearman value is
first converted to `r = 2 sin(pi rho / 6)`. Without that step the achieved rank correlation
would fall short by up to about 0.02.

## Methods

| Method | Dependence sample | When it fits |
|---|---|---|
| `iman_conover` (default) | Fixed normal scores, randomly permuted per input, then decorrelated and mixed with the Cholesky factor of the target matrix (Iman and Conover, 1982). | The general choice. The scores are fixed, so the achieved correlation lands very close to the target even for small runs. |
| `gaussian_copula` | A multivariate normal sample. | When you want the textbook Gaussian dependence structure. Joint extremes are rare: two inputs are almost independent far out in the tails. |
| `t_copula` | A multivariate t sample with `df` degrees of freedom. | When extremes come together, such as several costs blowing up in the same bad year. Lower `df` gives more joint tail events; as `df` grows it approaches the Gaussian copula. |

With the same rank correlation, all three give similar results in the middle of the
distributions and differ in the tails. For a 0.5 rank correlation between two inputs, a t
copula with `df: 3` gives about 2.5 times as many samples where both exceed their 99th
percentile as the Gaussian copula.

## Valid matrices and `adjust`

The pairs form a symmetric matrix with ones on the diagonal. Not every set of pairs is
possible: labour cannot be strongly correlated with both material and delay while material and
delay are strongly negatively correlated. Mathematically, the matrix must be positive
semidefinite. The converted Pearson matrix is checked too.

An impossible matrix is an error that names the problem:

```text
correlations: invalid correlation matrix for labour, material, delay: it is not positive
semidefinite (smallest eigenvalue -0.8), so the pairs contradict each other; fix the values,
or set adjust: true to use the nearest valid matrix
```

With `adjust: true`, kerteriz replaces it by the nearest valid correlation matrix (Higham's
alternating projections, 2002) and runs with that. Both matrices are kept: the run information
records the `requested` and the `used` matrix, and `adjusted: true`. Review the used matrix; a
large change means the stated values need rethinking.

Other errors, each naming the pair: an input that does not exist, a constant (constants cannot
be correlated), an input paired with itself, a pair given twice, a value outside [-1, 1],
`t_copula` without `df`, and `df` with any other method.

## Reading the result

```python
from kerteriz import Model, simulate

result = simulate(Model.from_yaml("examples/project_cost/model.yaml"), n=10_000, seed=42)
print(result.info["correlation"])  # method, df, names, requested and used matrix
print(result.correlation())  # achieved Spearman matrix
print(result.correlation("pearson", names=["labour", "material", "total"]))
```

`result.correlation(kind="spearman", names=None)` returns the correlation matrix achieved in the
samples as a DataFrame, over every input and output or over `names`. Compare the input pairs
with the `used` matrix: they differ only by sampling noise, which shrinks as `n` grows (with
`n = 20000` typically by less than 0.01). Inputs with many tied values, such as an empirical
input with few distinct values, reach slightly lower rank correlations because ties cannot be
ordered. The rows for outputs show how strongly each input moves with an output; in the
example, `delay` has the highest rank correlation with `total`, so delay drives the total most. `kind="pearson"` gives the
ordinary linear correlation of the values. Booleans count as 0 and 1.

## Python API

```python
from kerteriz import PERT, Correlation, Normal, sample

c = Correlation.from_pairs(
    ["labour", "material"],
    [{"between": ["labour", "material"], "value": 0.6}],  # or ("labour", "material", 0.6)
    method="t_copula",
    df=5,
    adjust=False,
)
draws = sample(
    {"labour": PERT(80, 100, 150), "material": Normal(50, 5)},
    10_000,
    seed=1,
    correlation=c,
)
```

- `Correlation.from_pairs(names, pairs, method, df, adjust)` builds and validates;
  `c.matrix`, `c.requested`, `c.adjusted`, `c.to_dict()`.
- `kerteriz.correlation.build_matrix(names, pairs)`, `is_valid(matrix)` and
  `nearest_correlation(matrix)` work on plain matrices.
- `Model.correlation()` returns the model's `Correlation` or `None`.
