# Site productivity

`data.csv` holds 120 synthetic days of work on construction sites, generated with a fixed seed
from known coefficients, for trying the statistics and regression functions
([docs/statistics.md](../../docs/statistics.md)).
The seed was chosen for a clear demonstration; real data will often be less tidy.

| Column | Meaning |
|---|---|
| `crew_size` | People on site, 4 to 12. |
| `experience_years` | Average experience of the crew, 1 to 20 years. |
| `temperature_c` | Air temperature, -5 to 35 °C; missing on 3 rows. |
| `shift` | `day`, `evening` or `night`. |
| `output_m2` | Square meters finished that day. |
| `on_target` | `yes` if the day met its target, else `no`. |

## How the data were generated

`output_m2` is linear in the drivers plus normal noise with standard deviation 6:

| Term | True coefficient |
|---|---|
| intercept | 20 |
| `crew_size` | 6 |
| `experience_years` | 1.5 |
| `temperature_c` | -0.4 |
| `shift` evening (against day) | -5 |
| `shift` night (against day) | -12 |

`on_target` is `yes` with probability `1 / (1 + exp(-z))`, drawn independently of the noise in
`output_m2`, where `z` is:

| Term | True coefficient (log odds) |
|---|---|
| intercept | -9 |
| `crew_size` | 0.8 |
| `experience_years` | 0.2 |
| `temperature_c` | -0.05 |
| `shift` evening (against day) | -0.5 |
| `shift` night (against day) | -1.5 |

Both regressions in kerteriz recover every true coefficient inside its 95 % confidence
interval:

```python
from kerteriz import regress

x = ["crew_size", "experience_years", "temperature_c", "shift"]
linear = regress("examples/site_productivity/data.csv", "output_m2", x)
logistic = regress("examples/site_productivity/data.csv", "on_target", x, kind="logistic")
print(linear.text())
```
