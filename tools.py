import joblib
import pandas as pd
import shap
import ast
import re
import numpy as np

# -------------------------------
# Safe input parsing
# -------------------------------
def safe_parse_input(data):
    if isinstance(data, dict): return data
    if not isinstance(data, str): return None
    match = re.search(r"\{.*\}", data, re.DOTALL)
    if match:
        try: return ast.literal_eval(match.group())
        except: return None
    return None

# -------------------------------
# Load Reliable Clinical Model
# -------------------------------
model = joblib.load("models/xgb_model_clinical.pkl")      # XGBoost (train_xgboost_clinical.py)
feature_names = joblib.load("models/clinical_features.pkl")
explainer = shap.TreeExplainer(model)

# Same text -> number codes as in training (train_xgboost_clinical.py)
CP_MAP = {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3}
RESTECG_MAP = {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2}
SLOPE_MAP = {"upsloping": 0, "flat": 1, "downsloping": 2}
THAL_MAP = {"normal": 1, "fixed defect": 2, "reversable defect": 3}


def _to_binary(value):
    """True/'TRUE'/'Yes'/1 -> 1, everything else -> 0."""
    if isinstance(value, str):
        return 1 if value.strip().lower() in ("true", "yes", "1") else 0
    return 1 if bool(value) else 0


def _lookup(mapping, value, default):
    """Case-insensitive text -> code lookup with a training-time default."""
    return mapping.get(str(value).strip().lower(), default)


def preprocess_input(data_dict):
    """Turn one patient's form values into the 13 numeric features, in training order.

    Reads single values from the dict (not from a DataFrame column), so Gender,
    fbs and exang are converted correctly. Accepts 'thalachh' or 'thalch' for
    max heart rate (the app sends 'thalachh', the model was trained on 'thalch').
    """
    d = dict(data_dict)
    gender = d.get("Gender", d.get("sex", "Male"))
    row = {
        "age": d.get("age", d.get("Age", 0)),
        "sex": 1 if str(gender).strip().lower() in ("male", "1") else 0,
        "cp": _lookup(CP_MAP, d.get("cp"), 0),
        "trestbps": d.get("trestbps", 0),
        "chol": d.get("chol", 0),
        "fbs": _to_binary(d.get("fbs", False)),
        "restecg": _lookup(RESTECG_MAP, d.get("restecg"), 0),
        "thalch": d.get("thalch", d.get("thalachh", 0)),
        "exang": _to_binary(d.get("exang", False)),
        "oldpeak": d.get("oldpeak", 0),
        "slope": _lookup(SLOPE_MAP, d.get("slope"), 1),
        "ca": d.get("ca", 0),
        "thal": _lookup(THAL_MAP, d.get("thal"), 2),
    }
    df = pd.DataFrame([row])
    for col in feature_names:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    return df[feature_names]

def predict_heart_risk(data_dict):
    data_dict = safe_parse_input(data_dict)
    if data_dict is None: return 0.0
    df = preprocess_input(data_dict)
    prob = model.predict_proba(df)[0][1]
    return float(prob)

def explain_prediction(data_dict):
    data_dict = safe_parse_input(data_dict)
    if data_dict is None: return []
    df = preprocess_input(data_dict)
    shap_values = explainer(df)
    
    if len(shap_values.values.shape) == 3:
        values = shap_values.values[0, :, 1]
    else:
        values = shap_values.values[0]
        
    feature_importance = {col: float(val) for col, val in zip(df.columns, values)}
    sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
    return sorted_features[:5]
