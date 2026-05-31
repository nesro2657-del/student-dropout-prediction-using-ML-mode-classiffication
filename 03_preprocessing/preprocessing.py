"""
03_preprocessing/preprocessing.py
Run: python 03_preprocessing/preprocessing.py
"""

import os
import pickle
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.impute          import SimpleImputer
from imblearn.over_sampling  import SMOTE

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH    = os.path.join(BASE_DIR, "01_data", "processed_data.csv")
SAVE_DIR     = os.path.dirname(__file__)
ARTIFACT_DIR = os.path.join(SAVE_DIR, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TARGET       = "Dropout"
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("\n[1] Loading data ...")
    df = pd.read_csv(DATA_PATH)
    print(f"    Shape: {df.shape}")
    return df

def define_features(df):
    print("\n[2] Defining feature groups")
    feature_cols     = [c for c in df.columns if c != TARGET]
    numeric_cols     = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(include="object").columns.tolist()
    print(f"    Numeric     ({len(numeric_cols)}) : {numeric_cols}")
    print(f"    Categorical ({len(categorical_cols)}) : {categorical_cols}")
    return feature_cols, numeric_cols, categorical_cols

def impute_missing(df, numeric_cols, categorical_cols):
    print("\n[3] Imputing missing values")
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")
    df[numeric_cols]     = num_imputer.fit_transform(df[numeric_cols])
    df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
    print(f"    Remaining nulls: {df.isnull().sum().sum()}  ✓")
    pickle.dump(num_imputer, open(os.path.join(ARTIFACT_DIR, "num_imputer.pkl"), "wb"))
    pickle.dump(cat_imputer, open(os.path.join(ARTIFACT_DIR, "cat_imputer.pkl"), "wb"))
    return df

def encode_categoricals(df, categorical_cols):
    print("\n[4] Encoding categorical columns")
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"    {col:<25} → {list(le.classes_)}")
    if df[TARGET].dtype == object:
        le_t = LabelEncoder()
        df[TARGET] = le_t.fit_transform(df[TARGET])
        pickle.dump(le_t, open(os.path.join(ARTIFACT_DIR, "le_target.pkl"), "wb"))
    pickle.dump(label_encoders, open(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"), "wb"))
    print("    Encoders saved → artifacts/")
    return df

def split_data(df, feature_cols):
    print("\n[5] Train / Test split (80/20, stratified)")
    X = df[feature_cols]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"    Train : {X_train.shape[0]:,} rows")
    print(f"    Test  : {X_test.shape[0]:,} rows")
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test):
    print("\n[6] Scaling (StandardScaler — fit on train only)")
    scaler    = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_s  = pd.DataFrame(scaler.transform(X_test),      columns=X_test.columns)
    print(f"    Train mean ≈ {X_train_s.mean().mean():.4f}  (target: 0)")
    print(f"    Train std  ≈ {X_train_s.std().mean():.4f}   (target: 1)")
    pickle.dump(scaler, open(os.path.join(ARTIFACT_DIR, "scaler.pkl"), "wb"))
    print("    Scaler saved → artifacts/scaler.pkl")
    return X_train_s, X_test_s

def apply_smote(X_train, y_train):
    print("\n[7] SMOTE (train only)")
    print("    Before:", dict(y_train.value_counts()))
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print("    After :", dict(pd.Series(y_res).value_counts()))
    return X_res, y_res

def save_splits(X_train, X_test, y_train, y_test):
    print("\n[8] Saving splits ...")
    pd.DataFrame(X_train).to_csv(os.path.join(SAVE_DIR, "X_train.csv"), index=False)
    pd.DataFrame(X_test).to_csv( os.path.join(SAVE_DIR, "X_test.csv"),  index=False)
    pd.Series(y_train, name=TARGET).to_csv(os.path.join(SAVE_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(SAVE_DIR, "y_test.csv"), index=False)
    print("    X_train.csv / X_test.csv / y_train.csv / y_test.csv  ✓")

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 03 — PREPROCESSING")
    print("=" * 55)

    df = load_data()
    feature_cols, numeric_cols, categorical_cols = define_features(df)
    df = impute_missing(df, numeric_cols, categorical_cols)
    df = encode_categoricals(df, categorical_cols)
    X_train, X_test, y_train, y_test = split_data(df, feature_cols)
    X_train_s, X_test_s              = scale_features(X_train, X_test)
    X_train_res, y_train_res         = apply_smote(X_train_s, y_train)
    save_splits(X_train_res, X_test_s, y_train_res, y_test)

    print("\n" + "=" * 55)
    print("  DONE — next: python 04_modeling/train_models.py")
    print("=" * 55)