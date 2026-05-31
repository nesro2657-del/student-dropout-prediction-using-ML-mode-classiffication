"""
02_eda/eda_analysis.py
Run: python 02_eda/eda_analysis.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "01_data", "processed_data.csv")
PLOT_DIR  = os.path.join(os.path.dirname(__file__), "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

TARGET = "Dropout"
NUMERIC_FEATURES = [
    "Age", "Family_Income", "Study_Hours_per_Day", "Attendance_Rate",
    "Assignment_Delay_Days", "Travel_Time_Minutes", "Stress_Index",
    "GPA", "Semester_GPA", "CGPA",
]
CATEGORICAL_FEATURES = [
    "Gender", "Internet_Access", "Part_Time_Job",
    "Scholarship", "Semester", "Department",
]

# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("\n[1] Loading data ...")
    df = pd.read_csv(DATA_PATH)
    print(f"    Shape: {df.shape}")
    return df

def plot_target_distribution(df):
    print("[2] Target distribution")
    counts = df[TARGET].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(["No Dropout", "Dropout"], counts.values, color=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Dropout Distribution (Count)", fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[1].pie(counts.values, labels=["No Dropout", "Dropout"],
                colors=["#2ecc71", "#e74c3c"], autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Dropout Distribution (%)", fontweight="bold")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "01_target_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")

def plot_categorical_dropout(df):
    print("[3] Dropout rate by categorical features")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    for idx, feature in enumerate(CATEGORICAL_FEATURES):
        if feature not in df.columns:
            continue
        grp = (df.groupby(feature)[TARGET]
                 .agg(["count", "sum", "mean"])
                 .reset_index())
        grp["dropout_rate"] = grp["mean"] * 100
        grp = grp.sort_values("dropout_rate", ascending=False)
        axes[idx].bar(grp[feature], grp["dropout_rate"], color="#e74c3c", alpha=0.7)
        axes[idx].set_title(f"Dropout Rate by {feature}", fontweight="bold")
        axes[idx].set_ylabel("Dropout Rate (%)")
        axes[idx].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "02_categorical_dropout_rates.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")

def plot_boxplots(df):
    print("[4] Box plots")
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    fig, axes = plt.subplots(2, (len(cols) + 1) // 2, figsize=(20, 10))
    axes = axes.ravel()
    for idx, feature in enumerate(cols):
        df.boxplot(column=feature, by=TARGET, ax=axes[idx])
        axes[idx].set_title(feature)
        axes[idx].set_xlabel("Dropout (0=No, 1=Yes)")
    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Numeric Features by Dropout Status", fontsize=14)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "03_boxplots.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")

def plot_correlation_matrix(df):
    print("[5] Correlation matrix")
    cols = [c for c in NUMERIC_FEATURES if c in df.columns] + [TARGET]
    corr = df[cols].corr()
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, fmt=".2f")
    plt.title("Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "04_correlation_matrix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")
    print("\n    Top correlations with Dropout:")
    for feat, val in corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).items():
        print(f"    {feat:<30} {val:+.3f}")
    return corr

def run_ttests(df):
    print("\n[6] T-tests")
    print(f"    {'Feature':<30} {'t-stat':>8}  {'p-value':>10}  {'Cohen d':>8}")
    print("    " + "-" * 60)
    for feat in [c for c in NUMERIC_FEATURES if c in df.columns]:
        g1 = df[df[TARGET] == 1][feat].dropna()
        g0 = df[df[TARGET] == 0][feat].dropna()
        t, p = stats.ttest_ind(g1, g0)
        pooled = np.sqrt(((len(g1)-1)*g1.std()**2 + (len(g0)-1)*g0.std()**2) / (len(g1)+len(g0)-2))
        d   = (g1.mean() - g0.mean()) / pooled
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        print(f"    {feat:<30} {t:>8.3f}  {p:>10.2e}  {d:>8.3f}  {sig}")

def plot_feature_importance(df, corr):
    print("\n[7] Feature importance")
    rows = []
    for feat in [c for c in NUMERIC_FEATURES if c in df.columns]:
        c  = abs(corr.loc[feat, TARGET])
        g1 = df[df[TARGET] == 1][feat].dropna()
        g0 = df[df[TARGET] == 0][feat].dropna()
        pooled = np.sqrt(((len(g1)-1)*g1.std()**2 + (len(g0)-1)*g0.std()**2) / (len(g1)+len(g0)-2))
        d = abs((g1.mean() - g0.mean()) / pooled)
        rows.append({"Feature": feat, "Correlation": c, "Effect_Size": d,
                     "Importance_Score": (c + d / 5) / 2})
    fi = pd.DataFrame(rows).sort_values("Importance_Score", ascending=False)
    plt.figure(figsize=(10, 7))
    plt.barh(fi["Feature"], fi["Importance_Score"], color="#3498db", alpha=0.8)
    plt.xlabel("Importance Score")
    plt.title("Feature Importance", fontweight="bold")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "05_feature_importance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {out}")
    print(fi.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 02 — EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    df   = load_data()
    plot_target_distribution(df)
    plot_categorical_dropout(df)
    plot_boxplots(df)
    corr = plot_correlation_matrix(df)
    run_ttests(df)
    plot_feature_importance(df, corr)

    print("\n" + "=" * 55)
    print(f"  DONE — plots saved to: {PLOT_DIR}")
    print("  Next: python 03_preprocessing/preprocessing.py")
    print("=" * 55)