"""
train.py
--------
Trains and compares several classification models for predicting
credit card approval, selects the best performer, and saves:
- the trained model pipeline (models/best_model.joblib)
- a metrics summary (results/metrics.json)
- comparison + confusion matrix + ROC curve plots (images/)

Run:
    python src/train.py
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from preprocessing import build_preprocessor, load_data, split_features_target

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    }


def main():
    df = load_data("data/credit_card_approval.csv")
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()
    models = get_models()

    results = {}
    fitted_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        }
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(f"{name:20s} -> {metrics}")

    # Select best model by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC = {results[best_name]['roc_auc']})")

    # Save model
    joblib.dump(best_pipeline, "models/best_model.joblib")

    # Save metrics
    with open("results/metrics.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    # --- Plot 1: model comparison bar chart ---
    metrics_df = pd.DataFrame(results).T
    metrics_df[["accuracy", "precision", "recall", "f1_score", "roc_auc"]].plot(
        kind="bar", figsize=(10, 6)
    )
    plt.title("Model Comparison — Credit Card Approval Prediction")
    plt.ylabel("Score")
    plt.xticks(rotation=20)
    plt.ylim(0, 1)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("images/model_comparison.png", dpi=150)
    plt.close()

    # --- Plot 2: Confusion matrix for best model ---
    y_pred_best = best_pipeline.predict(X_test)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_best, display_labels=["Rejected", "Approved"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig("images/confusion_matrix.png", dpi=150)
    plt.close()

    # --- Plot 3: ROC curve for all models ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, pipe in fitted_pipelines.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curves — All Models")
    plt.tight_layout()
    plt.savefig("images/roc_curves.png", dpi=150)
    plt.close()

    # --- Plot 4: Feature correlation heatmap (numeric features) ---
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/correlation_heatmap.png", dpi=150)
    plt.close()

    print("\nSaved: models/best_model.joblib, results/metrics.json, images/*.png")


if __name__ == "__main__":
    main()
