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

# Standard Agent (if needed elsewhere, but kept minimal for now)
def assess_patient(patient_query):
    # This can be expanded later if you want a full conversational agent
    return llm.invoke(patient_query)
