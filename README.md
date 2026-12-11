# SIGAI_M01 — Machine Failure Prediction

Predictive maintenance on the **AI4I 2020 Predictive Maintenance** dataset (UCI).
Given sensor readings from a machine cycle, predict whether the machine will fail.

**ACM SIGAI ML Tasks, Season 2 — Task 1.**

---

## Result

Tuned Random Forest on engineered features, evaluated once on a held-out 20% test set:

| Metric | Value |
|---|---|
| Accuracy | 0.992 |
| Precision | 0.919 |
| Recall | 0.838 |
| F1 | 0.877 |
| ROC-AUC | 0.977 |
| PR-AUC | 0.874 |

For context: 3.39% of cycles fail, so predicting "never fails" already scores 96.6%
accuracy while detecting nothing. PR-AUC is the honest metric here — 0.874 against a
0.034 random baseline.

## Approach in short

1. **Remove leakage.** The dataset ships `TWF`, `HDF`, `PWF`, `OSF`, `RNF` — one flag per
   failure mode, recorded *after* diagnosis. They sum to exactly the target, so a model
   using them learns nothing useful. Dropped, along with the ID columns.
2. **Stratified 60/20/20 split** — train for fitting and tuning, validation for the
   decision threshold and feature choice, test touched once at the end.
3. **Handle the imbalance** with balanced class weights and PR-AUC as the selection
   metric, not accuracy.
4. **Compare four models** (logistic regression, k-NN, decision tree, random forest) with
   5-fold stratified cross-validation, then tune the winner.
5. **Engineer three physical features** — temperature difference, mechanical power
   (`torque × 2π × rpm / 60`), and torque × tool wear. These lifted cross-validated
   PR-AUC from 0.773 to 0.901, because failures depend on the *combination* of torque and
   speed rather than either alone.
6. **One scikit-learn `Pipeline`** holds imputation, scaling and encoding, so nothing is
   fitted on validation or test data.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
jupyter notebook SIGAI_M01_machine_failure.ipynb
```

Then **Kernel → Restart & Run All**. The notebook runs top to bottom from a fresh kernel
with `SEED = 42` and no manual steps.

The dataset is **not** included. Download `ai4i2020.csv` from
<https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset> and put
it in `data/ai4i2020.csv`.

```
.
├── SIGAI_M01_machine_failure.ipynb   # code + outputs + written answers (Q1, Q2, Q3)
├── README.md
├── requirements.txt
└── data/ai4i2020.csv                 # not submitted
```

## What is in the notebook

| Section | Contents |
|---|---|
| Q1 | Model comparison, tuning, metrics, threshold selection |
| Q2 | Target and features explained, missing values, duplicates, sanity checks, leakage |
| Q3 | Six plots, three findings, three engineered features, the pipeline and why it blocks leakage |

## Notes and limitations

* The dataset is synthetic (generated from a real milling-machine model), so real wear
  patterns drift more than this.
* The threshold (0.36) encodes a cost trade-off between missed failures and unnecessary
  inspections. It was chosen on validation data and should be re-chosen per deployment.
* No deep learning and no boosted-tree libraries were used, per the task rules.
