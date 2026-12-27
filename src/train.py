"""Train and evaluate six classifiers on the UCI ILPD dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             RocCurveDisplay)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from data import FEATURES, TARGET, load_dataset

RANDOM_STATE = 42


def prepare_xy(df: pd.DataFrame):
    df = df.copy()
    # UCI Selector: 1 = liver patient; 2 = non-liver patient.
    y_raw = pd.to_numeric(df[TARGET], errors="coerce")
    y = y_raw.map({1: 1, 2: 0})
    valid = y.notna()
    X = df.loc[valid, FEATURES].copy()
    y = y.loc[valid].astype(int)
    X["Gender"] = X["Gender"].astype("string").str.strip().str.title()
    for col in FEATURES:
        if col != "Gender":
            X[col] = pd.to_numeric(X[col], errors="coerce")
    return X, y


def build_preprocessor():
    numeric = [c for c in FEATURES if c != "Gender"]
    numeric_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, ["Gender"]),
    ])


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.04,
                                 subsample=0.85, colsample_bytree=0.85,
                                 eval_metric="logloss", random_state=RANDOM_STATE,
                                 n_jobs=-1, verbosity=0),
    }


def positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def main():
    parser = argparse.ArgumentParser(description="Train ILPD liver-disease classification models")
    parser.add_argument("--data", default=None, help="Optional path to a local ILPD CSV")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--no-smote", action="store_true", help="Disable SMOTE oversampling")
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.4:
        parser.error("--test-size must be between 0.1 and 0.4")

    root = Path(__file__).resolve().parents[1]
    artifacts = root / "artifacts"
    reports = root / "reports"
    artifacts.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)

    df = load_dataset(args.data)
    X, y = prepare_xy(df)
    print(f"Dataset shape: {df.shape}; usable rows: {len(X)}")
    print("Class counts (1=liver disease, 0=no liver disease):")
    print(y.value_counts().sort_index())

    # Exploratory data analysis outputs.
    summary = [
        f"Dataset shape: {df.shape}",
        "\nMissing values by column:",
        df.isna().sum().to_string(),
        "\nNumeric descriptive statistics:",
        X.select_dtypes(include=np.number).describe().round(3).to_string(),
        "\nClass counts (0=no disease, 1=liver disease):",
        y.value_counts().sort_index().to_string(),
    ]
    (reports / "dataset_summary.txt").write_text("\n".join(summary), encoding="utf-8")

    plt.figure(figsize=(6, 4))
    y.map({0: "No liver disease", 1: "Liver disease"}).value_counts().reindex(
        ["No liver disease", "Liver disease"]
    ).plot(kind="bar")
    plt.title("ILPD Target Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of records")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(reports / "class_distribution.png", dpi=160)
    plt.close()

    numeric_eda = X.select_dtypes(include=np.number).copy()
    numeric_eda["Target"] = y
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_eda.corr(numeric_only=True), cmap="coolwarm", center=0, annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(reports / "correlation_heatmap.png", dpi=160)
    plt.close()

    # Hold out the test set BEFORE resampling to avoid synthetic-data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE
    )
    results, fitted = [], {}
    fig, ax = plt.subplots(figsize=(9, 7))

    for name, estimator in make_models().items():
        steps = [("preprocess", build_preprocessor())]
        if not args.no_smote:
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)))
        steps.append(("classifier", estimator))
        model = ImbPipeline(steps)
        try:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            scores = positive_scores(model, X_test)
            row = {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1-score": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, scores),
            }
            results.append(row)
            fitted[name] = model
            RocCurveDisplay.from_predictions(y_test, scores, name=name, ax=ax)
            print(f"\n{name}\n{classification_report(y_test, pred, zero_division=0)}")
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["No disease", "Liver disease"],
                        yticklabels=["No disease", "Liver disease"])
            plt.title(f"Confusion Matrix — {name}")
            plt.xlabel("Predicted label")
            plt.ylabel("True label")
            plt.tight_layout()
            plt.savefig(reports / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=160)
            plt.close()
        except Exception as exc:
            warnings.warn(f"Skipping {name}: {exc}")

    if not results:
        raise RuntimeError("No models trained successfully. Check the dataset and dependencies.")
    metrics = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    metrics.to_csv(reports / "model_comparison.csv", index=False)
    print("\nModel comparison:\n", metrics.to_string(index=False))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Chance")
    ax.set_title("ROC Curve Comparison — ILPD")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(reports / "roc_curves.png", dpi=180)
    plt.close(fig)

    plt.figure(figsize=(10, 5))
    plot_df = metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]]
    plot_df.plot(kind="bar", figsize=(11, 5), ylim=(0, 1), rot=20)
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(reports / "model_comparison.png", dpi=180)
    plt.close()

    # Random Forest impurity-based importance (on transformed feature names).
    if "Random Forest" in fitted:
        rf = fitted["Random Forest"]
        pre = rf.named_steps["preprocess"]
        names = pre.get_feature_names_out()
        importances = rf.named_steps["classifier"].feature_importances_
        fi = pd.DataFrame({"Feature": names, "Importance": importances}).sort_values("Importance", ascending=False)
        fi.to_csv(reports / "feature_importance.csv", index=False)
        plt.figure(figsize=(9, 6))
        plt.barh(fi.head(12)["Feature"].iloc[::-1], fi.head(12)["Importance"].iloc[::-1])
        plt.title("Random Forest Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(reports / "feature_importance.png", dpi=180)
        plt.close()

    best_name = str(metrics.iloc[0]["Model"])
    joblib.dump(fitted[best_name], artifacts / "best_model.joblib")
    (artifacts / "best_model.txt").write_text(
        f"Best model by held-out ROC-AUC: {best_name}\n"
        f"ROC-AUC: {metrics.iloc[0]['ROC-AUC']:.4f}\n"
        "This is an educational model, not a medical diagnostic device.\n",
        encoding="utf-8"
    )
    print(f"\nSaved best model ({best_name}) and reports to {root}")


if __name__ == "__main__":
    main()
