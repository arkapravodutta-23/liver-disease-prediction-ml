# Liver Disease Prediction and Analysis Using Machine Learning

A reproducible machine-learning project that explores the **Indian Liver Patient Dataset (ILPD)** and compares six binary classifiers: Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (SVM), K-Nearest Neighbors (KNN), and XGBoost.

> **Important medical disclaimer:** This repository is an educational machine-learning demonstration. It is not clinically validated and must not be used to diagnose, screen, treat, or make decisions about any person's health.

## Project objectives

- Explore the ILPD data and inspect class distribution and missing values.
- Prepare numeric and categorical features using median/mode imputation, one-hot encoding, and standardization.
- Address class imbalance using SMOTE on training data only.
- Train and compare six classifiers using a stratified hold-out test set.
- Report accuracy, precision, recall, F1-score, and ROC-AUC.
- Generate confusion matrices, ROC curves, a model comparison plot, and Random Forest feature importance.

## Dataset

The project fetches dataset **ID 225** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) using `ucimlrepo`. The dataset contains 583 records and 10 input features. Its original `Selector` target is mapped as:

- `1` → liver-disease class
- `2` → non-liver-disease class

The features are Age, Gender, TB, DB, Alkphos, Sgpt, Sgot, TP, ALB, and A/G Ratio. The original dataset is imbalanced, so the training split is resampled with SMOTE. The test split is never resampled, preventing synthetic samples from leaking into evaluation.

**Dataset citation:** Ramana, B. & Venkateswarlu, N. (2022). *ILPD (Indian Liver Patient Dataset)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D02C. Dataset license: CC BY 4.0. Please retain attribution if redistributing the dataset.

## Repository structure

```text
liver-disease-ml/
├── artifacts/                 # Trained model outputs (created after training)
├── reports/                   # Metrics and plots (created after training)
├── src/
│   ├── data.py                # Dataset loading and column normalization
│   ├── train.py               # Preprocessing, training, evaluation, plots
│   └── predict.py             # Command-line prediction demonstration
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/liver-disease-ml.git
cd liver-disease-ml
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

Fetch the dataset from UCI and train all models:

```bash
python src/train.py
```

Optional: use a downloaded local ILPD CSV:

```bash
python src/train.py --data path/to/Indian_Liver_Patient_Dataset.csv
```

Disable SMOTE for a baseline comparison:

```bash
python src/train.py --no-smote
```

The script uses a fixed random seed (`42`) and stratified train/test split. All imputing, encoding, scaling, and SMOTE operations are placed inside the training pipeline. The held-out test set is not used to fit preprocessing or resampling steps.

## Outputs

After a successful run:

| File | Description |
|---|---|
| `reports/dataset_summary.txt` | Dataset dimensions, missing values, descriptive statistics, and class counts |
| `reports/class_distribution.png` | Original target class distribution |
| `reports/correlation_heatmap.png` | Correlation heatmap for numeric features and target |
| `reports/model_comparison.csv` | Metrics for each successfully trained model |
| `reports/model_comparison.png` | Metric comparison chart |
| `reports/roc_curves.png` | ROC curves for the models |
| `reports/confusion_matrix_*.png` | Individual confusion matrices |
| `reports/feature_importance.csv` | Random Forest feature importance |
| `reports/feature_importance.png` | Feature importance chart |
| `artifacts/best_model.joblib` | Model with the highest held-out ROC-AUC |
| `artifacts/best_model.txt` | Selected model and score |

The best model is selected by **ROC-AUC on the held-out test split**. Results can vary with library versions and dataset revisions; run the project to generate your own results. Do not copy unverified metrics into a résumé.

## Example prediction

First run training. Then provide values for all ten input features:

```bash
python src/predict.py --age 45 --gender Male --tb 1.2 --db 0.4 \
  --alkphos 200 --sgpt 30 --sgot 40 --tp 6.5 --alb 3.2 --ag-ratio 0.9
```

The prediction script expects measurements in the same units and format as the dataset. Its probability is a model score, not a calibrated clinical risk estimate.

## Methodology notes

1. **Split first:** Stratified train/test split is performed before resampling.
2. **Preprocessing:** Numeric values are median-imputed and standardized. Gender is mode-imputed and one-hot encoded.
3. **Balancing:** SMOTE is applied only to the training fold inside each model pipeline.
4. **Evaluation:** The untouched test set is used for all reported metrics and plots. Recall and ROC-AUC are included because accuracy alone can hide minority-class errors.
5. **Feature importance:** Random Forest impurity-based importance is provided as a model-specific exploratory measure; it does not establish causation.

## Limitations

- ILPD is a small, historical dataset and may not represent current or diverse patient populations.
- The dataset's labels and measurements may contain noise or limitations.
- A single train/test split gives an uncertain estimate of generalization. Cross-validation and external validation would be needed for stronger research claims.
- SMOTE creates synthetic training examples; it does not add new real patient data.
- Feature importance is not a causal explanation.

## Suggested next improvements

- Add repeated stratified cross-validation with confidence intervals.
- Tune hyperparameters using nested cross-validation.
- Add calibration and decision-threshold analysis.
- Add subgroup performance analysis and external validation before making any clinical claims.

## License

Code in this repository is provided under the MIT License (see `LICENSE`). The ILPD dataset is separately licensed under CC BY 4.0 and remains subject to its original attribution and license terms.
