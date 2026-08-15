# Empirical Evaluation: Linear Regression, Logistic Regression & Decision Tree on Absenteeism at Work

An empirical comparison of three supervised learning algorithms — **Linear Regression**, **Logistic Regression**, and a **Decision Tree Classifier** — applied to the UCI **Absenteeism at Work** dataset.

## Dataset

- **Source:** Martiniano, A., Ferreira, R. (2012). *Absenteeism at work* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X882
- **Records:** 740 absence records from a courier company in Brazil (Jul 2007 – Jul 2010)
- **Features:** 20 attributes (demographics, transport, workload, health/lifestyle habits, etc.)
- **Target:** `Absenteeism time in hours`
- No missing values.

The raw file is included at `data/Absenteeism_at_work.csv`.

## Problem framing

| Task | Model | Target |
|---|---|---|
| Regression | Linear Regression | `Absenteeism time in hours` (continuous) |
| Binary classification | Logistic Regression | `High` (> median hours) vs `Low` (≤ median hours) |
| Binary classification | Decision Tree | same binary target as above |

The `ID` column is dropped (not predictive). Features are standardized (`StandardScaler`) for the two linear models; the Decision Tree uses the raw feature scale since tree splits are scale-invariant. An 80/20 train/test split (stratified on the binary target) is shared across all three models so results are directly comparable.

## How to run

```bash
pip install -r requirements.txt
python src/analysis.py
```

All plots, metrics tables, and a `metrics.json` summary are written to `results/`. The script also works unmodified in Google Colab — if `data/Absenteeism_at_work.csv` isn't found locally it falls back to fetching the dataset directly.

## Results

### Linear Regression (continuous absenteeism hours)

| Metric | Value |
|---|---|
| MAE | 6.59 |
| RMSE | 12.76 |
| R² | 0.166 |

Linear Regression explains only a modest share of the variance (R² ≈ 0.17). This is expected: the target is heavily right-skewed (a small number of employees have very large absence counts, up to 120 hours), which a linear model struggles to capture.

![Actual vs Predicted](results/linear_regression_actual_vs_pred.png)

### Classification: Logistic Regression vs Decision Tree

Binary target threshold: **3 hours** (dataset median). Classes are reasonably balanced (401 Low / 339 High).

| Metric | Logistic Regression | Decision Tree |
|---|---|---|
| Accuracy | 0.710 | 0.764 |
| Precision | 0.667 | 0.720 |
| Recall | 0.735 | 0.794 |
| F1 | 0.699 | 0.755 |
| ROC AUC | 0.804 | 0.840 |

![ROC Curves](results/roc_curves.png)
![Confusion Matrices](results/confusion_matrices.png)

The Decision Tree (depth-limited to 5) outperforms Logistic Regression across every metric, suggesting the decision boundary between high/low absenteeism is non-linear — some features (e.g. reason for absence, disciplinary failure) act more like threshold/categorical splits than linear predictors.

![Decision Tree](results/decision_tree.png)
![Feature Importance](results/dt_feature_importance.png)

### Correlation overview

![Correlation Heatmap](results/correlation_heatmap.png)

## Conclusion

- **Linear Regression** is a weak fit for raw absenteeism hours due to skew and outliers; log-transforming the target or using a non-linear regressor would likely improve it.
- For the binary framing, the **Decision Tree** beats **Logistic Regression** on every metric, indicating non-linear interactions among features (e.g., reason for absence, disciplinary failure, workload) matter more than a linear combination.
- Overall, tree-based models appear better suited to this dataset than purely linear approaches — a natural next step would be ensemble methods (Random Forest, Gradient Boosting) for further gains.

## Project structure

```
.
├── data/
│   └── Absenteeism_at_work.csv
├── src/
│   └── analysis.py
├── results/            # generated plots, tables, metrics.json
├── requirements.txt
└── README.md
```

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib.
