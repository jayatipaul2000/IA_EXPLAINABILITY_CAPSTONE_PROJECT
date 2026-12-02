import os
from langchain_community.llms import Ollama
from tools import predict_heart_risk, explain_prediction

# Initialize LLM
llm = Ollama(model="llama3")

def get_refined_prediction(initial_risk, features, feedback):
    """
    Uses LLM to adjust/explain the risk based on qualitative patient feedback.
    """
    prompt = f"""
    You are a Senior Cardiologist. 
    A machine learning model predicted a {initial_risk}% heart disease risk for a patient.
    
    The top contributing factors from the model were: {features}
    
    The patient provided the following additional context/feedback: 
    "{feedback}"
    
    Based on your medical expertise, analyze if the patient's feedback should lower or increase the perceived risk.
    You MUST provide your final numerical risk estimate in the exact format: REFINED_RISK: [Value]%
    Then, provide a brief clinical justification.
    
    Example response:
    REFINED_RISK: 35%
    JUSTIFICATION: The patient's high activity level offsets the borderline blood pressure.
    """
    
    try:
        response = llm.invoke(prompt)
        return response
    except Exception as e:
        return f"Error connecting to LLM: {str(e)}"

def get_llm_explanation(initial_risk, features, patient_data):
    """
    Generates a natural language explanation of the clinical risk factors,
    including current patient values and clinical norms, without mentioning SHAP values.
    """
    prompt = f"""
    You are a Senior Cardiologist explaining a machine learning prediction to a patient.
    The model predicts a {initial_risk}% risk of heart disease.
    
    The top clinical factors and their impact direction are provided here for your context: {features}
    (IMPORTANT: Positive scores INCREASE risk, while negative scores DECREASE risk. DO NOT mention these numerical scores in your response).

    The patient's current clinical values are:
    {patient_data}

    In your explanation:
    1. For each key factor, state the patient's current value and compare it to standard clinical norms (e.g., Blood Pressure < 120/80, Cholesterol < 200 mg/dl, etc.).
    2. Explain whether these values are driving the risk up or helping to lower it, based on the clinical context.
    3. Suggest immediate next steps the patient should take (lifestyle, follow-ups, or testing).
    
    Address the patient directly. Keep the response professional, clear, empathetic, and under 250 words.
    IMPORTANT: Do not include the numerical impact/SHAP scores in your explanation. Do not end your response with a question.
    """
    try:
        return llm.invoke(prompt)
    except Exception as e:
        return f"Error connecting to LLM: {str(e)}"

# Standard Agent (if needed elsewhere, but kept minimal for now)
def assess_patient(patient_query):
    # This can be expanded later if you want a full conversational agent
    return llm.invoke(patient_query)
