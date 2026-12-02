"""A very simple tool-calling agent for the heart-risk app.

The user asks a question about the patient they entered. The LLM decides
which of two tools to call, reads the result, and answers in plain English.

Tools:
  1. get_risk_and_factors  -> the model's risk % and the top SHAP factors
  2. compare_with_normal   -> one patient value vs a general reference range
"""
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from tools import predict_heart_risk, explain_prediction

AGENT_MODEL = "llama3.2"   # supports tool calling in Ollama (llama3 does not)

NAMES = {"age": "Age", "sex": "Gender", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
         "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
         "thalch": "Max heart rate", "exang": "Exercise angina", "oldpeak": "ST depression",
         "slope": "ST slope", "ca": "Major vessels", "thal": "Thalassemia"}


def make_tools(patient):
    """Create the tools for ONE patient, so the LLM never has to retype their data."""

    @tool
    def get_risk_and_factors() -> str:
        """Get this patient's predicted heart-disease risk (%) and the 5 factors
        that pushed the prediction up or down the most."""
        risk = predict_heart_risk(patient) * 100
        lines = [f"Predicted risk: {risk:.1f}%", "Top factors:"]
        for feature, value in explain_prediction(patient):
            direction = "RAISES risk" if value > 0 else "LOWERS risk"
            lines.append(f"- {NAMES.get(feature, feature)}: {direction}")
        return "\n".join(lines)

    @tool
    def compare_with_normal(measure: str) -> str:
        """Compare one of this patient's values with a general reference range.
        measure must be one of: blood_pressure, cholesterol, max_heart_rate, st_depression."""
        m = measure.lower().strip()
        if "pressure" in m or m == "bp":
            v = patient["trestbps"]
            level = "normal" if v < 120 else "elevated" if v < 130 else "high"
            return f"Resting blood pressure {v} mm Hg is {level} (normal is below 120)."
        if "chol" in m:
            v = patient["chol"]
            level = "desirable" if v < 200 else "borderline high" if v < 240 else "high"
            return f"Cholesterol {v} mg/dl is {level} (desirable is below 200)."
        if "heart" in m or "rate" in m:
            v, expected = patient["thalachh"], 220 - patient["age"]
            return (f"Max heart rate {v} is {v / expected:.0%} of the age-predicted maximum "
                    f"({expected} = 220 - age). Below about 85% can be a warning sign in exercise tests.")
        if "st" in m or "depression" in m or "oldpeak" in m:
            v = patient["oldpeak"]
            level = "normal" if v < 1 else "abnormal (1 mm or more)"
            return f"ST depression {v} mm is {level}."
        return "Unknown measure. Use blood_pressure, cholesterol, max_heart_rate or st_depression."

    return [get_risk_and_factors, compare_with_normal]


SYSTEM_PROMPT = """You are a helpful assistant explaining a heart-disease risk model to a patient.
Use the tools to get facts. Never invent numbers. Answer in 2-4 simple sentences.
These are general reference ranges, not a diagnosis: remind the user to see a doctor."""


def ask_heart_agent(question, patient, max_steps=4):
    """Answer a question about one patient. Returns (answer, list of tools used)."""
    tools = make_tools(patient)
    by_name = {t.name: t for t in tools}
    llm = ChatOllama(model=AGENT_MODEL, temperature=0).bind_tools(tools)

    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    used = []
    for _ in range(max_steps):
        reply = llm.invoke(messages)            # 1. the LLM answers OR asks for a tool
        messages.append(reply)
        if not reply.tool_calls:                # 2. no tool requested -> this is the answer
            return reply.content, used
        for call in reply.tool_calls:           # 3. run each requested tool
            used.append(call["name"])
            try:
                result = by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        # 4. loop: the LLM now sees the tool results and continues
    return "Sorry, I could not finish. Please ask a doctor.", used
