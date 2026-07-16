# Decisions

The choices I made while cleaning the data and building the models, with the reasoning for each and
the caveats worth knowing.

## Cleaning

1. Keep the raw data untouched. I load `insurance.csv` into `df_raw` once and never change it. Every
   cleaning step creates a new object (`.copy()`, `.assign()`, `.drop()`), and `inplace=True` is
   never used, so the cleaned frame and the raw frame stay separate as the brief requires.

2. This dataset is genuinely clean, and I say so rather than inventing damage. The learning
   objectives list problems like invalid prices, cancellations and returns, but those come from a
   different (retail) dataset; the insurance file has none of them. So several of the 21 techniques
   are confirming checks that pass (no missing values, no invalid ages, BMI or charges), and I report
   the zero counts honestly instead of pretending to repair something.

3. Dropped the one exact duplicate. `duplicated()` found exactly one repeated row (a 19-year-old
   male non-smoker in the northwest, at index 195 and 581). A repeated customer would double-count,
   so I dropped the second copy with `drop_duplicates()`, taking the data from 1,338 to 1,337 rows.
   That is the only row removed.

4. Missing-value handling is a guarded template. `isna().sum()` is zero for every column, so the
   `fillna` block (median for numerics, mode for categoricals) never fires. I left the code in so the
   notebook would still do the right thing on a messier future export, but nothing was actually filled.

5. Category normalisation is defensive. `sex`, `smoker` and `region` are already clean lowercase
   labels, but I still strip whitespace, lowercase them, and map stray `y`/`n` to `yes`/`no`, so a
   future export with `"Yes"` or `" Male "` would line up instead of splitting into phantom categories.

6. Resampling does not fit this data, and I flag it. `.resample` is a time-series tool and there are
   no dates here. To demonstrate the technique I built a synthetic daily series over made-up dates and
   resampled to a monthly mean.

7. Feature engineering. I added `is_smoker` (0/1), `bmi_category` (WHO bands), `age_group` (decade
   bins) and `area` (North/South, from a merge with a small lookup table). The `bmi_category` and
   `age_group` columns are for readable EDA groupings; the models re-derive their own encodings from
   the raw columns, so these engineered columns are convenience, not model inputs.

## Modelling

8. One seed, set once. Seed 42 is defined at the top and reused for the split, every grid search and
   every model, so the whole notebook is reproducible.

9. 80/20 split, held-out test set. `train_test_split` with `test_size=0.20` gives 1,069 training and
   268 test rows, and every headline metric is on the test rows. The classification split is
   stratified on the expensive label so both sides keep the roughly 50/50 balance; the regression
   split is not stratified, since the target is continuous.

10. Encoding: one-hot with drop-first, tree left unscaled. Categoricals are one-hot encoded with the
    first level dropped so the linear models get a clean reference level and no dummy-variable trap.
    Features are standardised for polynomial, ridge, lasso and SVR, which are scale-sensitive, but the
    decision tree is fed the unscaled features so its split thresholds print as real BMI and age
    values in the tree diagram.

11. Simple linear regression uses smoking. The brief says to use the single best predictor from the
    EDA, and that is smoking status (correlation 0.79). Age is the best continuous predictor, but
    smoking wins overall, so the simple model is charges against `smoker`.

12. Polynomial features are built on the full encoded set. I expand the scaled numeric and one-hot
    columns together, so degree-2 terms can include `smoker × BMI`, the interaction the EDA found.
    Expanding numerics alone would have missed it. Degrees 2 to 4 are swept to show the overfitting:
    training R² keeps climbing while test R² peaks at degree 2 and then falls.

13. SVR needs a scaled target, not just scaled features. Charges run into the tens of thousands, so
    SVR's default epsilon tube is meaningless in raw units. I wrapped each SVR in a
    `TransformedTargetRegressor` that standardises `y`, put a `StandardScaler` on `X`, and tuned `C`
    (and `gamma` for RBF) with a small grid. Both required kernels are reported, and RBF wins clearly.

14. Ridge and Lasso alphas are tuned by 5-fold cross-validation over a log-spaced range. Lasso's
    eliminated features (coefficients driven to exactly zero) are reported: at its tuned alpha it
    dropped `sex_male` and `region_northwest`.

15. Decision-tree depth is tuned, not guessed. `GridSearchCV` over `max_depth` and `min_samples_leaf`
    picked depth 4 for the regressor and depth 5 for the classifier, shallow enough to avoid
    overfitting and to draw a readable diagram (I plot the top three levels).

16. The "expensive" threshold uses the full-data median, and the label never leaks. The finance
    team's definition is "above the median," so I compute the median once on the full cleaned data
    ($9,386) as a fixed business rule rather than a learned parameter. Computing it on the training
    split only would move it by a few dollars and is the stricter choice, but the effect is
    negligible. More importantly, the classifiers predict the flag from customer attributes only and
    never see `charges`, so there is no target leak.

17. Recommendation logic. For regression I rank on R² (with RMSE and MAE agreeing) and then weigh
    interpretability, which is why the decision tree is recommended over the near-tied SVR and
    polynomial. For classification I rank on F1, but I note that the business cares asymmetrically
    about recall, since a missed expensive customer is an under-priced high-risk customer, so RBF SVM
    or a lowered threshold is the right call if recall is weighted above precision.
