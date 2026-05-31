import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
RAW_DATA_PATH = os.path.join(os.path.dirname(__file__), "student_dropout_dataset_v3.csv")
SAVE_PATH     = os.path.join(os.path.dirname(__file__), "processed_data.csv")

# ─────────────────────────────────────────────────────────────────────────────
def load_data(path):
    print("\n[1] Loading dataset ...")
    df = pd.read_csv(path)
    print(f"    Rows    : {df.shape[0]:,}")
    print(f"    Columns : {df.shape[1]}")
    return df

def column_inventory(df):
    print("\n[2] Column inventory")
    numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    print(f"    Numeric     ({len(numeric_cols)}) : {numeric_cols}")
    print(f"    Categorical ({len(categorical_cols)}) : {categorical_cols}")
    return numeric_cols, categorical_cols

def check_target(df, target="Dropout"):
    print(f"\n[3] Target column: '{target}'")
    counts = df[target].value_counts()
    pcts   = df[target].value_counts(normalize=True) * 100
    for cls in counts.index:
        bar = "█" * int(pcts[cls] / 2)
        print(f"    Class {cls} → {counts[cls]:,} ({pcts[cls]:.1f}%)  {bar}")
    ratio = counts.max() / counts.min()
    print(f"    Imbalance ratio : {ratio:.2f}x")
    if ratio > 1.5:
        print("    ⚠  Class imbalance detected — will handle with SMOTE in step 03.")

def check_missing(df):
    print("\n[4] Missing values")
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("    ✓ No missing values.")
    else:
        for col, cnt in missing.items():
            pct      = cnt / len(df) * 100
            strategy = "drop column" if pct > 40 else ("mode/median fill" if pct < 5 else "imputation needed")
            print(f"    {col:<30} {cnt:>5} ({pct:5.1f}%)  → {strategy}")

def check_duplicates(df):
    print("\n[5] Duplicate rows")
    n = df.duplicated().sum()
    if n > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"    ⚠  {n} duplicates removed. New shape: {df.shape}")
    else:
        print("    ✓ No duplicates.")
    return df

def check_ranges(df):
    print("\n[6] Numeric range check")
    expected = {
        "Age"                   : (15, 60),
        "GPA"                   : (0.0, 4.0),
        "Semester_GPA"          : (0.0, 4.0),
        "CGPA"                  : (0.0, 4.0),
        "Attendance_Rate"       : (0, 100),
        "Study_Hours_per_Day"   : (0, 24),
        "Assignment_Delay_Days" : (0, 30),
        "Stress_Index"          : (0, 10),
    }
    for col, (lo, hi) in expected.items():
        if col not in df.columns:
            continue
        out    = df[(df[col] < lo) | (df[col] > hi)]
        status = f"✓  [{df[col].min():.1f} – {df[col].max():.1f}]"
        if len(out) > 0:
            status = f"⚠  {len(out)} out-of-range  [{df[col].min():.1f} – {df[col].max():.1f}]"
        print(f"    {col:<30} {status}")

def clean_categoricals(df, cat_cols):
    print("\n[7] Cleaning categorical columns")
    for col in cat_cols:
        df[col] = df[col].str.strip()
        print(f"    {col:<25} ✓")
    return df

def save_data(df, path):
    print(f"\n[8] Saving → {path}")
    df.to_csv(path, index=False)
    print(f"    ✓ {df.shape[0]:,} rows × {df.shape[1]} columns saved")

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 01 — DATA SETUP & AUDIT")
    print("=" * 55)

    df = load_data(RAW_DATA_PATH)
    numeric_cols, categorical_cols = column_inventory(df)
    check_target(df)
    check_missing(df)
    df = check_duplicates(df)
    check_ranges(df)
    df = clean_categoricals(df, categorical_cols)
    save_data(df, SAVE_PATH)

    print("\n" + "=" * 55)
    print("  DONE — next: python 03_preprocessing/preprocessing.py")
    print("=" * 55)