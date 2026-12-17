# SIGAI_M01: Machine Failure Prediction

This project is my solution for the machine failure prediction task using the AI4I 2020 Predictive Maintenance dataset. The goal is to take sensor readings from a machine cycle and predict if the machine will fail.

This is Task 1 for the ACM SIGAI ML Tasks, Season 2.

---

## Result

I tuned a Random Forest model using the features I engineered and tested it once on a 20% test set.

| Metric | Value |
|---|---|
| Accuracy | 0.992 |
| Precision | 0.919 |
| Recall | 0.838 |
| F1 | 0.877 |
| ROC-AUC | 0.977 |
| PR-AUC | 0.874 |

Keep in mind that only 3.39% of cycles actually fail. If a model just predicted "never fails," it would already get 96.6% accuracy, which is obviously useless. PR-AUC is the better metric here. 0.874 is much better than the 0.034 random chance baseline.

## What I did

1. Dropped the leakage. The dataset came with `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` columns. These are flags for each failure type that are recorded *after* the diagnosis happens. They are not an exact copy of the target: 27 of 10,000 rows disagree (`RNF` is the noisy one, appearing on 18 healthy rows), but the other four flags appear only on failures (330 of 339), so keeping them would still be reading the answer. I dropped these and the ID columns immediately so they wouldn't mess up the model.
2. Data split. I used a 60/20/20 split. I used the 60% to train and tune, the 20% to figure out the decision threshold and feature selection, and the final 20% test set stayed untouched until the end.
3. Handled imbalance. Because there are way more working cycles than failures, I used balanced class weights and focused on PR-AUC instead of just accuracy.
4. Compared models. I tried out logistic regression, k-NN, decision trees, and a random forest using 5-fold stratified cross-validation. I went with the random forest in the end and tuned it.
5. Engineered features. I added three new physical features: temperature difference, mechanical power (`torque × 2π × rpm / 60`), and torque multiplied by tool wear. These features helped a lot. They boosted the cross-validated PR-AUC from 0.773 up to 0.901, since the machine failures are usually caused by a mix of torque and speed.
6. Used a Pipeline. I put the imputation, scaling, and encoding into a single scikit-learn `Pipeline` to make sure I wasn't fitting anything on the validation or test sets by accident.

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

After opening it, go to **Kernel → Restart & Run All**. The notebook is set to run from start to finish using `SEED = 42`.

I didn't include the dataset because of the file size. You can download `ai4i2020.csv` from <https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset> and save it as `data/ai4i2020.csv`.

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
| Q1 | Model comparison, tuning, metrics, and threshold selection |
| Q2 | Explanation of targets and features, fixing missing values/duplicates, and leakage checks |
| Q3 | Six plots, my findings, the three engineered features, and how the pipeline works |

## Notes and limitations

* The dataset is synthetic, based on a milling machine model. Real-world wear patterns probably drift a bit more than this.
* I picked a threshold of 0.36 based on the cost of a missed failure versus an unnecessary inspection. You'd probably want to adjust this depending on the situation.
* Per the task rules, I didn't use deep learning or boosted-tree libraries.
