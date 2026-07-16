# HealthGuard Insurance: understanding, predicting and flagging medical charges

EECE 5644, Mini-Project #02. HealthGuard Insurance prices its plans off outdated actuarial tables,
which under-prices the high-risk customers it loses money on and over-prices the low-risk ones who
leave for cheaper competitors. This project builds a data-driven replacement from the company's own
records (the Kaggle `mirichoi0218/insurance` dataset: age, sex, BMI, children, smoking status,
region, and the charges actually billed).

The single notebook runs top to bottom in four parts: it profiles and cleans the raw file through
21 labelled pandas techniques (keeping the raw data untouched and never using `inplace=True`), does
the exploratory analysis the stakeholder asked for, builds and compares seven regression models to
predict yearly charges, and builds three classifiers to flag whether a customer will be "expensive"
(charges above the median). One seed (`SEED = 42`) is set once and reused, and every headline number
is scored on a held-out 20% test set.

## What is in here

All files sit at the top level of the repo.

```
insurance_analysis.ipynb   the notebook: profile -> clean (21 techniques) -> EDA -> regression -> classification
insurance.csv              raw Kaggle export (1,338 rows; also auto-downloaded if missing)
insurance_clean.csv        cleaned + feature-engineered data (1,337 rows, 11 columns)
FINDINGS.md                the graded write-up: answers to Requirements 1, 2 and 3
DECISIONS.md               the cleaning and modelling choices, with the caveats
data_dictionary.md         columns in the cleaned file
requirements.txt           pinned package versions
figures/                   the charts used in the findings (EDA, model comparisons, trees)
```

## Getting the data

The dataset is the Kaggle dataset `mirichoi0218/insurance`, a single `insurance.csv` (about 55 KB,
1,338 rows, plain UTF-8). It is small, so it is committed to the repo and there is no download step
for a normal clone. If you want to fetch it yourself:

From the website: download it from https://www.kaggle.com/datasets/mirichoi0218/insurance, unzip it,
and put `insurance.csv` next to the notebook.

With kagglehub (the notebook falls back to this on its own if the file is missing):

```python
import kagglehub, shutil, os
p = kagglehub.dataset_download("mirichoi0218/insurance")
shutil.copy(os.path.join(p, "insurance.csv"), "insurance.csv")
```

With the Kaggle CLI (needs a `~/.kaggle/kaggle.json` token):

```bash
kaggle datasets download -d mirichoi0218/insurance -p . --unzip
```

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name mp02 --display-name "mp02 (.venv)"

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=mp02 \
  insurance_analysis.ipynb
```

Or just open `insurance_analysis.ipynb` in Jupyter and run everything from the top. Running it
regenerates `insurance_clean.csv` and every PNG in `figures/`.

## Main findings

- Smoking is the strongest driver by far. Smokers cost about \$32,050 a year on average against
  \$8,441 for non-smokers, and smoking correlates with charges at 0.79 versus 0.30 for age and 0.20
  for BMI.
- The main pattern is an interaction. BMI barely moves charges for non-smokers, but for smokers
  charges jump once BMI crosses 30 (obese). The high-cost group is obese smokers (about \$41,600 a
  year), not smokers or obese customers on their own.
- The tuned decision tree is the best charge predictor, with an R² of 0.90 and a typical error (MAE)
  of about \$2,620 on unseen customers. RBF-kernel SVR (0.89) and a degree-2 polynomial (0.88) are
  close behind, and plain multiple linear regression reaches 0.81. Pushing the polynomial to degree 4
  overfits (training R² keeps rising while test R² falls to 0.80).
- Flagging expensive customers (charges above the \$9,386 median) from their attributes alone works
  well: the decision tree reaches 94% accuracy and an F1 of 0.93, again on smoking, BMI and age.

See FINDINGS.md for the full write-up of all three requirements, DECISIONS.md for the cleaning and
modelling choices, and data_dictionary.md for the columns in the cleaned file.
