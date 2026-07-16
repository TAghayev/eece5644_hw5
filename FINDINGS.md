# Findings

Every number here comes from running `insurance_analysis.ipynb` on the cleaned data (1,337 rows,
one exact duplicate removed from the 1,338-row raw file). The models are scored on an 80/20 split
(1,069 training rows, 268 test rows, seed 42), so the headline metrics are all on the 268 customers
the models never saw during training or tuning.

The short version is that smoking drives almost everything. Smokers cost about 3.8 times what
non-smokers cost, and the pattern worth flagging is that BMI only matters for smokers, so obese
smokers are the real high-cost group. A tuned decision tree predicts yearly charges within about
$2,600 (R² 0.90) and, using the same drivers, flags "expensive" customers with 94% accuracy.

## 1. Understand our customers first (EDA)

Ranked by correlation with charges, smoking (0.79) dominates, then age (0.30), BMI (0.20), number
of children (0.07) and sex (0.06, negligible). Region barely moves the needle: the Southeast is a
little pricier at about $14,700 average against roughly $12,300 in the Southwest, and even that gap
is mostly a smoking and BMI story.

Smoking is the headline. Smokers average about $32,050 a year against $8,441 for non-smokers, and
the two distributions barely overlap. No other single attribute comes close.

![Charges by smoking status](figures/charges_by_smoker.png)

The pattern worth showing the board is an interaction. For non-smokers, BMI hardly changes charges
and the cost cloud stays flat. For smokers, charges jump sharply once BMI crosses 30 (the obese
threshold). So the expensive group is not "smokers" or "obese customers" on their own, it is obese
smokers, who average about $41,600 a year against roughly $9,800 for everyone else. A flat actuarial
table that priced smoking and weight separately would miss this, which is why the non-linear models
below beat a straight line.

![Charges vs BMI, split by smoking status](figures/charges_vs_bmi_by_smoker.png)

Age lifts costs steadily for everyone, but the scatter separates into clear bands: a cheap
non-smoker band and pricier smoker bands. Within each band the age slope is roughly linear, which is
why age is the best continuous single predictor even though smoking is the best predictor overall.

![Correlation matrix](figures/correlation_heatmap.png)

## 2. Predict the medical charges (Regression)

All seven models were scored on the same 268-customer test set. Lower MAE, MSE and RMSE is better;
higher R² is better.

| Model | MAE ($) | RMSE ($) | MSE ($M) | R² |
|-------|--------:|---------:|---------:|-----:|
| Decision Tree | 2,621 | 4,346 | 18.9 | 0.897 |
| SVR (RBF kernel) | 2,461 | 4,581 | 21.0 | 0.886 |
| Polynomial (degree 2) | 2,867 | 4,646 | 21.6 | 0.883 |
| Multiple Linear Regression | 4,177 | 5,956 | 35.5 | 0.807 |
| Ridge (L2) | 4,199 | 5,981 | 35.8 | 0.805 |
| Lasso (L1) | 4,189 | 5,997 | 36.0 | 0.804 |
| SVR (linear kernel) | 3,214 | 6,099 | 37.2 | 0.798 |
| Simple Linear Regression (smoker only) | 5,831 | 7,749 | 60.0 | 0.673 |

A few notes on the individual models:

- Simple linear regression on the single best predictor (smoking) already reaches R² 0.67. It is
  really a two-group mean: a non-smoker baseline of about $8,500 plus roughly $22,600 if the
  customer smokes.
- Multiple linear regression jumps to 0.81 with the rest of the features. Its coefficients read as a
  price list (smoking adds about $23,100, each BMI point about $320, each year of age about $250),
  but being linear it cannot express the obese-smoker interaction, which caps it around 0.81.
- Ridge and Lasso land in the same place as plain multiple regression (0.80 to 0.81). The data is
  not collinear or noisy enough for regularisation to help much. At its tuned alpha of about 59,
  Lasso zeroed out `sex_male` and `region_northwest`, confirming that sex and that region carry no
  useful signal.
- Polynomial regression is where the interaction gets captured. Degree 2 reaches 0.88. Pushing
  further overfits: degree 3 slips to 0.87 and degree 4 falls to 0.80 on the test set even as its
  training R² climbs to 0.87, with 494 features fitted on about 1,000 rows.

![Polynomial train vs test R² by degree](figures/poly_overfitting.png)

- SVR needs scaled features and a scaled target to work on dollar-scale charges. The RBF kernel
  (0.89) clearly beats the linear one (0.80), again because the signal is non-linear.
- The decision tree wins, with R² 0.90 and a typical error of about $2,620. Its first split is on
  smoking, then it splits smokers on BMI near 30 and everyone on age, which is the same structure
  the EDA showed.

![Decision tree for charges](figures/decision_tree_regression.png)

Recommendation: the tuned decision tree. It is the most accurate model and also the easiest to
explain, since the splits (smoking, then BMI, then age) can be read off the diagram and used to
justify a premium, which matters for a pricing tool that customers and regulators may question. RBF
SVR and the degree-2 polynomial are within a point or two but are harder to explain. The one caveat
is that a single tree can be unstable to small data changes, so if the pricing team prefers a plain,
auditable coefficient formula over a little accuracy, multiple linear regression (R² 0.81) is the
fallback.

## 3. Flag the expensive customers (Classification)

The finance team defines "expensive" as charges above the median, which on the cleaned data is
$9,386. That splits the customers almost exactly in half (668 expensive, 669 not). The label is
predicted from the customer attributes only, never from charges itself, which would be circular.
Three classifiers, the counterparts of the regression models, were compared on the same stratified
80/20 split.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|-----:|--------:|
| Decision Tree | 0.937 | 0.983 | 0.888 | 0.933 | 0.944 |
| SVM (RBF kernel) | 0.929 | 0.946 | 0.910 | 0.928 | 0.959 |
| SVM (linear kernel) | 0.925 | 0.932 | 0.918 | 0.925 | 0.954 |
| Logistic Regression | 0.907 | 0.898 | 0.918 | 0.908 | 0.953 |

All four do well, because the same smoking, BMI and age signal separates the expensive customers.
The decision tree's confusion matrix on the 268 test customers is:

| | predicted not expensive | predicted expensive |
|---|---:|---:|
| actual not expensive | 132 | 2 |
| actual expensive | 15 | 119 |

![Confusion matrix for the recommended classifier](figures/confusion_matrix.png)

Recommendation: the decision tree, for the same reasons as the regression. It has the best accuracy
(94%) and F1 (0.93) and the highest precision (0.98, so almost no false alarms), and it stays
interpretable. One caveat is worth putting in front of the stakeholder: the tree has the lowest
recall of the group (0.89), so it misses 15 of the 134 genuinely expensive customers, and a missed
expensive customer is exactly the under-pricing the company is trying to fix. If catching every
high-risk customer matters more than avoiding the occasional false alarm, RBF SVM is the better pick,
since it has higher recall (0.91) and the best ROC-AUC (0.96). The tree's decision threshold can also
be lowered to trade some precision for recall.

See DECISIONS.md for the cleaning and modelling choices behind these numbers, and data_dictionary.md
for the columns in the cleaned file.
