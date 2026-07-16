# Data dictionary: insurance_clean.csv

`insurance_clean.csv` has 1,337 rows and 11 columns, one row per customer. It is the cleaned output
of `insurance_analysis.ipynb`: the seven original columns from the raw Kaggle file (with `children`
renamed to `num_children`), plus four engineered columns. One exact duplicate row was removed from
the 1,338-row raw file; there were no missing values.

## Original columns

| Column | Type | Meaning | Values |
|--------|------|---------|--------|
| age | int64 | Customer age in years | 18 to 64 |
| sex | object | Customer sex | `female`, `male` |
| bmi | float64 | Body mass index (kg/m²) | 15.96 to 53.13 |
| num_children | int64 | Number of dependents covered (raw `children`) | 0 to 5 |
| smoker | object | Whether the customer smokes | `no`, `yes` |
| region | object | US residential quadrant | `northeast`, `northwest`, `southeast`, `southwest` |

## Engineered columns

| Column | Type | Meaning | Values |
|--------|------|---------|--------|
| is_smoker | int64 | Numeric smoking flag (1 = smoker) | 0 or 1 |
| bmi_category | object | WHO weight band from `bmi` | `underweight` (<18.5), `normal` (<25), `overweight` (<30), `obese` (≥30) |
| age_group | object | Decade band from `age` | `18-29`, `30-39`, `40-49`, `50-64` |
| area | object | Region rolled up to a half of the country | `North` (northeast/northwest), `South` (southeast/southwest) |

## Target

| Column | Type | Meaning | Units |
|--------|------|---------|-------|
| charges | float64 | Annual medical charges billed to the customer | US dollars, from \$1,121.87 to \$63,770.43, median \$9,386, mean about \$13,270 |

## Notes

- `charges` is the regression target and is also the basis for the classification label: a customer
  is "expensive" when `charges` is above the median (\$9,386). That label is computed in the notebook,
  not stored as a column, and it is never used as a model *feature*.
- The engineered columns are for readable EDA groupings and a merge demonstration. The models build
  their own encodings from the original columns (`age`, `bmi`, `num_children`, `sex`, `smoker`,
  `region`) via one-hot encoding with a dropped first level, so `is_smoker`, `bmi_category`,
  `age_group` and `area` are not fed to the models directly.
- Encoded feature names used in the model coefficients and tables are `sex_male`, `smoker_yes`,
  `region_northwest`, `region_southeast` and `region_southwest` (the dropped reference levels are
  `sex_female`, `smoker_no` and `region_northeast`).
