import streamlit as st
import time
import pandas as pd
import plotly.graph_objects as go
from tools import predict_heart_risk, explain_prediction
from agent import get_refined_prediction, get_llm_explanation
from heart_agent import ask_heart_agent
import re

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Heart Risk AI Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>
    .main { background-color: #f8fafc; color: #1e293b; }
    [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e2e8f0; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3em; background-color: #2563eb; color: white; font-weight: 600; }
    .feedback-box { background-color: #f1f5f9; padding: 20px; border-radius: 10px; border: 1px solid #cbd5e1; margin-top: 20px; }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# UI HELPERS
# -------------------------------
def show_gauge(prob, title="Risk Probability"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob,
        title={'text': title, 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1e293b"},
            'steps': [
                {'range': [0, 30], 'color': "#16a34a"},
                {'range': [30, 70], 'color': "#facc15"},
                {'range': [70, 100], 'color': "#dc2626"}
            ]
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def show_shap_chart(explanation):
    feature_map = {
        "age": "Age", "sex": "Gender", "cp": "Chest Pain Type",
        "trestbps": "Resting BP", "chol": "Cholesterol", "fbs": "Fasting Blood Sugar",
        "restecg": "Resting ECG", "thalachh": "Max Heart Rate", "thalch": "Max Heart Rate", "exang": "Exercise Angina",
        "oldpeak": "ST Depression", "slope": "ST Slope", "ca": "Major Vessels", "thal": "Thalassemia"
    }
    features = [feature_map.get(x[0], x[0]) for x in explanation]
    values = [x[1] for x in explanation]
    colors = ['#dc2626' if x > 0 else '#16a34a' for x in values]
    
    fig = go.Figure(go.Bar(
        x=values, y=features, orientation='h', marker_color=colors,
        text=[f"{'+' if v > 0 else ''}{v:.2f}" for v in values], textposition='auto',
    ))
    fig.update_layout(
        title="Impact on Prediction (SHAP, log-odds)",
        margin=dict(l=20, r=20, t=40, b=20), height=350,
        yaxis=dict(autorange="reversed")
    )
    return fig

def generate_detailed_explanation(explanation, percentage):
    feature_map = {
        "age": "Age", "sex": "Gender", "cp": "Chest Pain Type",
        "trestbps": "Resting BP", "chol": "Cholesterol", "fbs": "Fasting Sugar",
        "restecg": "Resting ECG", "thalachh": "Max Heart Rate", "thalch": "Max Heart Rate", "exang": "Exercise Angina",
        "oldpeak": "ST Depression", "slope": "ST Slope", "ca": "Major Vessels", "thal": "Thalassemia"
    }

    descriptions = {
        "thal": "Type of Thalassemia (genetic blood marker). Fixed or reversible defects strongly drive risk.",
        "cp": "Level of reported chest pain; asymptomatic is often a high-risk category in this model.",
        "ca": "Number of major heart vessels colored; indicators of potential blockage.",
        "oldpeak": "ST depression value; higher values suggest ischemia.",
        "age": "Clinical risk generally increases with chronological age.",
        "sex": "Hormonal and genetic risk profiles vary significantly by biological sex."
    }

    pos = [f for f, v in explanation if v > 0]
    
    html = f"### 🧠 AI Clinical Breakdown\n"
    html += f"The AI predicts a **{percentage}%** risk based on your clinical metrics.\n\n"
    
    if pos:
        html += "#### 🚩 Top Risk Drivers:\n"
        for feat in pos[:3]:
            name = feature_map.get(feat, feat)
            desc = descriptions.get(feat, "A contributing clinical factor.")
            html += f"- **{name}**: {desc}\n"
            
    return html

# -------------------------------
# SIDEBAR
# -------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2864/2864275.png", width=80)
    st.title("Patient Profile")
    
    with st.expander("👤 Basic Info", expanded=True):
        age = st.number_input("Age", 1, 120, 50)
        sex = st.selectbox("Gender", ["Male", "Female"])
        
    with st.expander("💓 Clinical Metrics", expanded=True):
        cp = st.selectbox("Chest Pain Type", ["typical angina", "atypical angina", "non-anginal", "asymptomatic"])
        trestbps = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        thalachh = st.number_input("Max Heart Rate", 60, 220, 150)
        oldpeak = st.slider("ST Depression", 0.0, 6.2, 1.0)

    with st.expander("🔬 Specialized", expanded=False):
        ca = st.selectbox("Major Vessels (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", ["normal", "fixed defect", "reversable defect"])
        slope = st.selectbox("ST Slope", ["upsloping", "flat", "downsloping"])
        restecg = st.selectbox("Resting ECG", ["normal", "st-t abnormality", "lv hypertrophy"])
        fbs = st.checkbox("Fasting Blood Sugar > 120")
        exang = st.checkbox("Exercise Induced Angina")

    st.divider()
    predict_btn = st.button("🚀 Run AI Analysis")

# -------------------------------
# MAIN CONTENT
# -------------------------------
st.title("🩺 Clinical Heart Risk Dashboard")
st.markdown("---")

if 'prediction_done' not in st.session_state:
    st.session_state.prediction_done = False
    st.session_state.patient_data = {}

if predict_btn:
    patient = {
        "age": age, "Gender": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "thalachh": thalachh, "oldpeak": oldpeak,
        "ca": ca, "thal": thal, "slope": slope, "restecg": restecg,
        "fbs": fbs, "exang": exang
    }
    
    with st.spinner("🔄 Analyzing clinical data..."):
        prob = predict_heart_risk(patient)
        st.session_state.patient_data = patient
        st.session_state.initial_prob = prob
        st.session_state.explanation = explain_prediction(patient)
        st.session_state.prediction_done = True

if st.session_state.prediction_done:
    initial_percentage = round(st.session_state.initial_prob * 100, 2)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(show_gauge(initial_percentage, "Model Prediction"), use_container_width=True)
    with c2:
        st.plotly_chart(show_shap_chart(st.session_state.explanation), use_container_width=True)

    st.divider()
    tab1, tab2 = st.tabs(["🧠 AI Narrative (Ollama)", "🔬 Static Clinical Info"])
    with tab1:
        with st.spinner("🤖 Ollama is generating narrative..."):
            llm_narrative = get_llm_explanation(initial_percentage, st.session_state.explanation, st.session_state.patient_data)
            st.markdown(llm_narrative)
    with tab2:
        st.markdown(generate_detailed_explanation(st.session_state.explanation, initial_percentage))

    st.markdown("---")
    
    # FEEDBACK SECTION
    st.subheader("💬 Qualitative Context & Expert Refinement")
    st.info("The model focuses on clinical labs. Provide symptomatic context below (e.g., 'I feel short of breath', 'I am a smoker') to get an expert refined score.")
    
    feedback = st.text_area("Enter symptoms or additional patient context:", 
                           placeholder="Example: I have chronic chest pain and my father had a heart attack at 50...")
    
    refine_btn = st.button("✨ Refine Prediction with Expert LLM")

    if refine_btn and feedback:
        with st.spinner("🤖 AI Expert is processing context..."):
            refined_response = get_refined_prediction(
                initial_percentage, 
                st.session_state.explanation, 
                feedback
            )
            
            match = re.search(r"REFINED_RISK:\s*([\d\.]+)%", refined_response)
            refined_val = float(match.group(1)) if match else initial_percentage
            
            st.markdown("<div class='feedback-box'>", unsafe_allow_html=True)
            st.markdown(f"### 🏥 Refined Expert Assessment")
            
            res_col1, res_col2 = st.columns([1, 2])
            with res_col1:
                st.plotly_chart(show_gauge(refined_val, "Expert Adjusted Risk"), use_container_width=True)
            with res_col2:
                justification = refined_response.split("JUSTIFICATION:")[1] if "JUSTIFICATION:" in refined_response else refined_response
                st.write(justification)
            st.markdown("</div>", unsafe_allow_html=True)

    # AGENT SECTION: ask questions; the agent picks a tool to answer
    st.markdown("---")
    st.subheader("🤖 Ask the AI Agent")
    agent_q = st.text_input("Ask about this patient:",
                            placeholder="e.g. Why is my risk high?  /  Is my cholesterol normal?")
    if st.button("Ask Agent") and agent_q:
        with st.spinner("🤖 Agent is thinking..."):
            answer, used = ask_heart_agent(agent_q, st.session_state.patient_data)
        st.write(answer)
        st.caption(f"Tools used: {', '.join(used) if used else 'none'}")
else:
    st.info("Input clinical data in the sidebar and click 'Run AI Analysis' to start.")
