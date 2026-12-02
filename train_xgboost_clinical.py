"""Train an XGBoost heart-disease model on the 13 UCI clinical features.

Uses the SAME preprocessing and the SAME 80/20 split (random_state=42) as
train_clinical_only.py, so the XGBoost and Random Forest results are directly
comparable. Hyperparameters are tuned with 5-fold cross-validation on the
training split only; the test split is used once, for the final evaluation.
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']


def load_and_preprocess(path="data/heart_disease_uci.csv"):
    """Same steps as train_clinical_only.py."""
    df = pd.read_csv(path)
    df['target'] = (df['num'] > 0).astype(int)

    df['cp'] = df['cp'].map({"typical angina": 0, "atypical angina": 1,
                             "non-anginal": 2, "asymptomatic": 3}).fillna(0)
    df['restecg'] = df['restecg'].map({"normal": 0, "st-t abnormality": 1,
                                       "lv hypertrophy": 2}).fillna(0)
    df['slope'] = df['slope'].map({"upsloping": 0, "flat": 1, "downsloping": 2}).fillna(1)
    df['thal'] = df['thal'].map({"normal": 1, "fixed defect": 2,
                                 "reversable defect": 3}).fillna(2)
    df['sex'] = df['sex'].map({'Male': 1, 'Female': 0}).fillna(1)
    df['fbs'] = df['fbs'].map({True: 1, False: 0}).fillna(0)
    df['exang'] = df['exang'].map({True: 1, False: 0}).fillna(0)

    for col in ['trestbps', 'chol', 'thalch', 'oldpeak', 'ca']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

    return df[FEATURES], df['target']


def split(X, y):
    """Identical split to train_clinical_only.py."""
    return train_test_split(X, y, test_size=0.2, random_state=42)


if __name__ == "__main__":
    X, y = load_and_preprocess()
    X_train, X_test, y_train, y_test = split(X, y)

    # Balance the classes, like class_weight='balanced' in the Random Forest
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [2, 3, 4, 5],
        'learning_rate': [0.03, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
    }
    grid = GridSearchCV(
        XGBClassifier(eval_metric='logloss', random_state=42,
                      scale_pos_weight=scale_pos_weight, n_jobs=1),
        param_grid,
        scoring='roc_auc',
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    print("Best parameters:", grid.best_params_)
    print(f"Cross-validated ROC-AUC on the training split: {grid.best_score_:.3f}")
    print(f"Test accuracy: {model.score(X_test, y_test) * 100:.2f}%")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/xgb_model_clinical.pkl")
    joblib.dump(FEATURES, "models/clinical_features.pkl")
    print("Saved models/xgb_model_clinical.pkl")
