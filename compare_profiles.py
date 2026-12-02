import joblib
import pandas as pd
import shap
from tools import preprocess_input, model

healthy = {
    "Age": 20, "Gender": "Female", "Chest_Pain": False, "Shortness_of_Breath": False,
    "Fatigue": False, "Palpitations": False, "Dizziness": False, "Swelling": False,
    "Pain_Arms_Jaw_Back": False, "Cold_Sweats_Nausea": False, "High_BP": False,
    "High_Cholesterol": False, "Diabetes": False, "Smoking": False, "Obesity": False,
    "Sedentary_Lifestyle": False, "Family_History": False, "Chronic_Stress": False,
    "trestbps": 110, "chol": 180, "thalch": 180, "oldpeak": 0.0, "ca": 0,
    "thal": "Normal", "slope": "upsloping", "restecg": "normal", "fbs": False, "exang": False
}

moderate = {
    "Age": 48, "Gender": "Male", "Chest_Pain": False, "Shortness_of_Breath": False,
    "Fatigue": True, "Palpitations": False, "Dizziness": True, "Swelling": False,
    "Pain_Arms_Jaw_Back": False, "Cold_Sweats_Nausea": False, "High_BP": False,
    "High_Cholesterol": True, "Diabetes": False, "Smoking": False, "Obesity": False,
    "Sedentary_Lifestyle": True, "Family_History": False, "Chronic_Stress": False,
    "trestbps": 135, "chol": 240, "thalch": 155, "oldpeak": 0.8, "ca": 1,
    "thal": "fixed defect", "slope": "flat", "restecg": "lv hypertrophy", "fbs": True, "exang": False
}

df_h = preprocess_input(healthy)
df_m = preprocess_input(moderate)

explainer = shap.TreeExplainer(model)
def _shap(df):
    v = explainer(df).values
    return v[0, :, 1] if v.ndim == 3 else v[0]   # Random Forest: 3-D, XGBoost: 2-D

shap_h = _shap(df_h)
shap_m = _shap(df_m)

feature_names = model.feature_names_in_

print(f"{'Feature':<20} | {'Healthy SHAP':<10} | {'Moderate SHAP':<10}")
print("-" * 45)
for i, name in enumerate(feature_names):
    print(f"{name:<20} | {shap_h[i]:>10.4f} | {shap_m[i]:>10.4f}")

print(f"\nFinal Healthy Risk: {model.predict_proba(df_h)[0][1]*100:.2f}%")
print(f"Final Moderate Risk: {model.predict_proba(df_m)[0][1]*100:.2f}%")
