import os
import pickle
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics         import accuracy_score, f1_score, roc_auc_score

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..")
PREP_DIR   = os.path.join(BASE_DIR, "03_preprocessing")
SAVE_DIR   = os.path.join(os.path.dirname(__file__), "saved_models")
os.makedirs(SAVE_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS     = 5

# ─────────────────────────────────────────────────────────────────────────────
def load_splits():
    print("\n[1] Loading preprocessed splits ...")
    X_train = pd.read_csv(os.path.join(PREP_DIR, "X_train.csv"))
    X_test  = pd.read_csv(os.path.join(PREP_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PREP_DIR, "y_train.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(PREP_DIR, "y_test.csv")).squeeze()
    print(f"    X_train : {X_train.shape}")
    print(f"    X_test  : {X_test.shape}")
    print(f"    y_train : {y_train.shape}  classes: {sorted(y_train.unique())}")
    print(f"    y_test  : {y_test.shape}   classes: {sorted(y_test.unique())}")
    return X_train, X_test, y_train, y_test


def define_models():
    print("\n[2] Defining models ...")
    models = {
        "Logistic Regression"   : LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree"         : DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest"         : RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting"     : GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM"                   : SVC(probability=True, random_state=RANDOM_STATE),
        "KNN"                   : KNeighborsClassifier(n_neighbors=5),
    }
    for name in models:
        print(f"    ✓ {name}")
    return models


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    print(f"\n[3] Training & evaluating ({CV_FOLDS}-fold cross-validation) ...")
    print()
    print(f"    {'Model':<25} {'CV Acc':>8}  {'Test Acc':>9}  {'F1':>7}  {'ROC-AUC':>8}")
    print("    " + "-" * 65)

    results = []

    for name, model in models.items():
        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=CV_FOLDS, scoring="accuracy")

        # Train on full training set
        model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc     = accuracy_score(y_test, y_pred)
        f1      = f1_score(y_test, y_pred, average="weighted")
        roc_auc = roc_auc_score(y_test, y_proba)
        cv_mean = cv_scores.mean()
        cv_std  = cv_scores.std()

        print(f"    {name:<25} {cv_mean:.4f}±{cv_std:.3f}  {acc:.4f}     {f1:.4f}   {roc_auc:.4f}")

        results.append({
            "Model"       : name,
            "CV_Accuracy" : round(cv_mean, 4),
            "CV_Std"      : round(cv_std, 4),
            "Test_Accuracy": round(acc, 4),
            "F1_Score"    : round(f1, 4),
            "ROC_AUC"     : round(roc_auc, 4),
        })

        # Save model
        fname = name.lower().replace(" ", "_") + ".pkl"
        pickle.dump(model, open(os.path.join(SAVE_DIR, fname), "wb"))

    return results


def save_results(results):
    print("\n[4] Saving results ...")
    df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    out = os.path.join(os.path.dirname(__file__), "model_results.csv")
    df.to_csv(out, index=False)
    print(f"    Saved → {out}")
    return df


def print_summary(df):
    best = df.iloc[0]
    print("\n" + "=" * 55)
    print("  TRAINING SUMMARY")
    print("=" * 55)
    print(f"  Models trained     : {len(df)}")
    print(f"  Best model         : {best['Model']}")
    print(f"  Best ROC-AUC       : {best['ROC_AUC']}")
    print(f"  Best Test Accuracy : {best['Test_Accuracy']}")
    print(f"  Best F1 Score      : {best['F1_Score']}")
    print(f"  Models saved in    : saved_models/")
    print("=" * 55)
    print("  Next: python 05_evaluation/evaluation.py")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 04 — MODEL TRAINING")
    print("=" * 55)

    X_train, X_test, y_train, y_test = load_splits()
    models                           = define_models()
    results                          = train_and_evaluate(models, X_train, X_test, y_train, y_test)
    results_df                       = save_results(results)
    print_summary(results_df)