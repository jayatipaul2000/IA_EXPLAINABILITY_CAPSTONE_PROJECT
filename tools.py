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
model = joblib.load("models/rf_model_clinical.pkl")
feature_names = joblib.load("models/clinical_features.pkl")
explainer = shap.TreeExplainer(model)

def preprocess_input(data_dict):
    df = pd.DataFrame([data_dict])
    
    # Map Gender
    df['sex'] = 1 if str(df.get('Gender', 'Male')).capitalize() == 'Male' else 0
    
    # Map Categorical
    cp_map = {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3}
    df['cp'] = df['cp'].map(cp_map).fillna(0) if 'cp' in df.columns else 0

    restecg_map = {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2}
    df['restecg'] = df['restecg'].map(restecg_map).fillna(0) if 'restecg' in df.columns else 0

    slope_map = {"upsloping": 0, "flat": 1, "downsloping": 2}
    df['slope'] = df['slope'].map(slope_map).fillna(1) if 'slope' in df.columns else 1

    thal_map = {"normal": 1, "fixed defect": 2, "reversable defect": 3}
    df['thal'] = df['thal'].map(thal_map).fillna(2) if 'thal' in df.columns else 2

    # Map Binary
    binary_map = {'TRUE': 1, 'FALSE': 0, 'Yes': 1, 'No': 0, True: 1, False: 0, 1: 1, 0: 0}
    df['fbs'] = binary_map.get(str(df.get('fbs', False)).upper(), 0)
    df['exang'] = binary_map.get(str(df.get('exang', False)).upper(), 0)

    # Rename age if needed
    if 'Age' in df.columns: df['age'] = df['Age']

    # Ensure all required features are present and numeric
    for col in feature_names:
        if col not in df.columns: df[col] = 0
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
