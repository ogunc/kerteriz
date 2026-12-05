# Monthly demand

`data.csv` holds 72 months of synthetic demand, January 2019 to December 2024, for trying the
forecasting functions ([docs/forecasting.md](../../docs/forecasting.md)).

| Column | Meaning |
|---|---|
| `month` | First day of the month. |
| `demand` | Units demanded in the month, rounded to one decimal. |

## How the data were generated

With `t = 0, 1, ..., 71` counting months from January 2019:

```text
demand_t = 500 + 4 t + 60 sin(2 pi t / 12) + e_t,   e_t independent normal, mean 0, std 20
```

a linear trend of 4 units a month, a yearly season with an amplitude of 60 units and noise,
drawn with NumPy's `default_rng(0)`, the first seed tried. The best possible forecast error
is therefore the noise itself: a standard deviation of 20 units a month.

```python
from kerteriz import forecast

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
print(f.text())
print(f.accuracy[["model", "mae", "mase"]])
```
