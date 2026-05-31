"""
05_evaluation/evaluation.py
Run: python 05_evaluation/evaluation.py
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score,
    confusion_matrix, roc_curve, classification_report
)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
PREP_DIR    = os.path.join(BASE_DIR, "03_preprocessing")
MODEL_DIR   = os.path.join(BASE_DIR, "04_modeling", "saved_models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_FILES = {
    "Logistic Regression" : "logistic_regression.pkl",
    "Decision Tree"       : "decision_tree.pkl",
    "Random Forest"       : "random_forest.pkl",
    "Gradient Boosting"   : "gradient_boosting.pkl",
    "SVM"                 : "svm.pkl",
    "KNN"                 : "knn.pkl",
}

# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("\n[1] Loading test data ...")
    X_test = pd.read_csv(os.path.join(PREP_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PREP_DIR, "y_test.csv")).squeeze()
    print(f"    X_test : {X_test.shape}")
    print(f"    y_test : {y_test.shape}")
    return X_test, y_test


def load_models():
    print("\n[2] Loading saved models ...")
    models = {}
    for name, fname in MODEL_FILES.items():
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            models[name] = pickle.load(open(path, "rb"))
            print(f"    ✓ {name}")
        else:
            print(f"    ✗ {name} — file not found: {fname}")
    return models


def evaluate_all(models, X_test, y_test):
    print("\n[3] Evaluating all models ...")
    print()
    print(f"    {'Model':<25} {'Accuracy':>9}  {'Precision':>10}  {'Recall':>7}  {'F1':>7}  {'ROC-AUC':>8}")
    print("    " + "-" * 75)

    results = []
    predictions = {}

    for name, model in models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc       = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall    = recall_score(y_test, y_pred, average="weighted")
        f1        = f1_score(y_test, y_pred, average="weighted")
        roc_auc   = roc_auc_score(y_test, y_proba)

        print(f"    {name:<25} {acc:.4f}     {precision:.4f}       {recall:.4f}   {f1:.4f}   {roc_auc:.4f}")

        results.append({
            "Model"     : name,
            "Accuracy"  : round(acc, 4),
            "Precision" : round(precision, 4),
            "Recall"    : round(recall, 4),
            "F1_Score"  : round(f1, 4),
            "ROC_AUC"   : round(roc_auc, 4),
        })
        predictions[name] = (y_pred, y_proba)

    return pd.DataFrame(results).sort_values("ROC_AUC", ascending=False).reset_index(drop=True), predictions


def plot_confusion_matrices(models, predictions, y_test):
    print("\n[4] Plotting confusion matrices ...")
    n    = len(models)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 5))
    axes = axes.ravel()

    for idx, (name, (y_pred, _)) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                    xticklabels=["No Dropout", "Dropout"],
                    yticklabels=["No Dropout", "Dropout"])
        acc = accuracy_score(y_test, y_pred)
        axes[idx].set_title(f"{name}\nAccuracy: {acc:.4f}", fontweight="bold")
        axes[idx].set_ylabel("Actual")
        axes[idx].set_xlabel("Predicted")

    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "01_confusion_matrices.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")


def plot_roc_curves(predictions, y_test):
    print("[5] Plotting ROC curves ...")
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    plt.figure(figsize=(10, 8))

    for (name, (_, y_proba)), color in zip(predictions.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc         = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name}  (AUC = {auc:.4f})", color=color, linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "02_roc_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")


def plot_metrics_comparison(results_df):
    print("[6] Plotting metrics comparison ...")
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    x       = np.arange(len(results_df))
    width   = 0.15
    colors  = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        ax.bar(x + i * width, results_df[metric], width, label=metric, color=color, alpha=0.85)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df["Model"], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "03_metrics_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")


def print_classification_reports(models, predictions, y_test):
    print("\n[7] Classification reports ...")
    report_path = os.path.join(RESULTS_DIR, "classification_reports.txt")
    with open(report_path, "w") as f:
        for name, (y_pred, _) in predictions.items():
            report = classification_report(y_test, y_pred,
                                           target_names=["No Dropout", "Dropout"])
            block  = f"\n{'='*55}\n  {name}\n{'='*55}\n{report}\n"
            print(block)
            f.write(block)
    print(f"    Saved → {report_path}")


def save_final_ranking(results_df):
    print("[8] Saving final ranking ...")
    out = os.path.join(RESULTS_DIR, "final_ranking.csv")
    results_df.to_csv(out, index=False)
    print(f"    Saved → {out}")


def print_summary(results_df):
    best  = results_df.iloc[0]
    worst = results_df.iloc[-1]
    print("\n" + "=" * 55)
    print("  FINAL EVALUATION SUMMARY")
    print("=" * 55)
    print(f"\n  {'Model':<25} {'Acc':>6}  {'F1':>6}  {'AUC':>6}")
    print("  " + "-" * 45)
    for _, row in results_df.iterrows():
        marker = "  ← BEST" if row["Model"] == best["Model"] else ""
        print(f"  {row['Model']:<25} {row['Accuracy']:>6.4f}  {row['F1_Score']:>6.4f}  {row['ROC_AUC']:>6.4f}{marker}")
    print("\n" + "=" * 55)
    print(f"  Best model  : {best['Model']}")
    print(f"  ROC-AUC     : {best['ROC_AUC']}")
    print(f"  Accuracy    : {best['Accuracy']}")
    print(f"  F1 Score    : {best['F1_Score']}")
    print("=" * 55)
    print(f"  Results saved in: 05_evaluation/results/")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 05 — EVALUATION")
    print("=" * 55)

    X_test, y_test           = load_data()
    models                   = load_models()
    results_df, predictions  = evaluate_all(models, X_test, y_test)
    plot_confusion_matrices(models, predictions, y_test)
    plot_roc_curves(predictions, y_test)
    plot_metrics_comparison(results_df)
    print_classification_reports(models, predictions, y_test)
    save_final_ranking(results_df)
    print_summary(results_df)