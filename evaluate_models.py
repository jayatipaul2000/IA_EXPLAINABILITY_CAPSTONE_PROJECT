"""Evaluate the XGBoost model against the original Random Forest.

1. Hold-out test set: the same 184 patients for both models.
2. 5-fold cross-validation repeated 5 times: a more stable estimate,
   because one test set of 184 patients is small.
Run train_xgboost_clinical.py first.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, confusion_matrix)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from train_xgboost_clinical import load_and_preprocess, split

X, y = load_and_preprocess()
X_train, X_test, y_train, y_test = split(X, y)

xgb = joblib.load("models/xgb_model_clinical.pkl")
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)                      # exactly as in train_clinical_only.py

def test_metrics(model):
    prob = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)                 # same decision rule as model.score()
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall (sensitivity)": recall_score(y_test, pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "Brier score (lower = better)": brier_score_loss(y_test, prob),
        "Confusion [TN FP FN TP]": f"{tn} {fp} {fn} {tp}",
    }

held_out = pd.DataFrame({"XGBoost": test_metrics(xgb), "Random Forest": test_metrics(rf)})
print(f"=== Hold-out test set ({len(y_test)} patients, {int(y_test.sum())} with heart disease) ===")
print(held_out.to_string(float_format=lambda v: f"{v:.3f}"))

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}
rows = {}
for name, model in [("XGBoost", xgb), ("Random Forest", rf)]:
    res = cross_validate(clone(model), X, y, cv=cv, scoring=scoring, n_jobs=-1)
    rows[name] = {k: f"{res['test_' + k].mean():.3f} ± {res['test_' + k].std():.3f}" for k in scoring}
cv_table = pd.DataFrame(rows)
print("\n=== 5-fold cross-validation x 5 repeats (all 920 patients), mean ± std ===")
print(cv_table.to_string())

held_out.to_csv("results_holdout_test.csv")
cv_table.to_csv("results_cross_validation.csv")
