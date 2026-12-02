import joblib
import pandas as pd
from tools import predict_heart_risk, explain_prediction
from agent import get_refined_prediction

# 1. Define a sample patient profile
sample_patient = {
    "age": 55,
    "Gender": "Male",
    "cp": "asymptomatic",
    "trestbps": 140,
    "chol": 250,
    "thalachh": 130,
    "oldpeak": 2.5,
    "ca": 1,
    "thal": "reversable defect",
    "slope": "flat",
    "restecg": "st-t abnormality",
    "fbs": True,
    "exang": True
}

# 2. Get the model's prediction and local explanation (SHAP)
print("--- Step 1: Running Model Prediction ---")
prob = predict_heart_risk(sample_patient)
initial_percentage = round(prob * 100, 2)
explanation = explain_prediction(sample_patient)

print(f"Predicted Risk: {initial_percentage}%")
print(f"Top Clinical Factors: {explanation}")
print("\n")

# 3. Use Ollama to generate a natural language explanation/refinement
print("--- Step 2: Generating LLM Explanation via Ollama ---")
patient_feedback = "The patient reports frequent shortness of breath during light walks and has a family history of early heart disease."

refined_response = get_refined_prediction(
    initial_percentage, 
    explanation, 
    patient_feedback
)

print("LLM Response from Ollama:")
print("-" * 30)
print(refined_response)
print("-" * 30)
