# Explainable Heart Disease Risk Agent

This is a clinical decision-support app built in Streamlit for the Intelligent Agents course at NIT Calicut. The user enters a patient's 13 clinical values, and the app:
- predicts heart-disease risk with an **XGBoost** model
- explains each prediction with **SHAP**
- has a local **tool-calling LangChain agent** (Llama 3.2 via Ollama) that answers questions about the result

> Research and educational prototype only. Not medical advice.

**Stack:** Python · XGBoost · scikit-learn · SHAP · Streamlit · Plotly · LangChain · Ollama (Llama 3.2, Llama 3)

## How it works

```
Patient's 13 clinical values (Streamlit form)
   → XGBoost model ──────────────► risk %
   → SHAP TreeExplainer ─────────► top factors raising / lowering the risk
   → "Ask the AI Agent" box:
        question → Llama 3.2 chooses a tool → tool result → plain-English answer
```

**The agent** (`heart_agent.py`) uses LangChain's `@tool` and `bind_tools`. The LLM decides which tool to call, if any, reads the result and answers in 2–4 sentences. It has two tools:

| Tool | What it returns |
|---|---|
| `get_risk_and_factors` | The model's risk % and the 5 strongest SHAP factors, each marked as raising or lowering the risk |
| `compare_with_normal` | One value (blood pressure, cholesterol, max heart rate, ST depression) compared with a general reference range |

Answers come from tool results, not the LLM's memory. The model runs locally, so patient data never leaves the machine.

The app also has two single-prompt LLM features in `agent.py`, both using Llama 3:
- a narrative explanation of the SHAP factors
- a "refined risk" that takes the patient's free-text context into account, with regex parsing of a `REFINED_RISK:` line

## Results

Both models use the same 13 UCI clinical features, the same preprocessing and the same 80/20 split (`random_state=42`). XGBoost hyperparameters were tuned with 5-fold cross-validation on the training split only.

**Held-out test set** (184 patients, 109 with heart disease):

| Metric | **XGBoost (used in the app)** | Random Forest baseline |
|---|---|---|
| Accuracy | **82.1%** | 83.2% |
| Precision | **89.6%** | 89.8% |
| Recall (sensitivity) | **78.9%** | 80.7% |
| Specificity | 86.7% | 86.7% |
| F1 | 0.839 | 0.850 |
| ROC-AUC | **0.907** | 0.909 |

**Cross-validation** (5 folds × 5 repeats over all 920 patients, mean ± std):

| Metric | XGBoost | Random Forest |
|---|---|---|
| Accuracy | 0.822 ± 0.027 | 0.818 ± 0.030 |
| Precision | 0.850 ± 0.029 | 0.841 ± 0.033 |
| Recall | 0.825 ± 0.037 | 0.828 ± 0.034 |
| ROC-AUC | 0.896 ± 0.021 | 0.887 ± 0.024 |

**What the numbers say:**
- **The two models perform about the same.** Random Forest is slightly ahead on the test set and XGBoost slightly ahead in cross-validation, but every difference is within the spread.
- **Recall is the weak point:** about 1 in 5 patients with heart disease is missed at a 0.5 threshold. A screening tool would use a lower threshold, accepting more false alarms.
- The XGBoost cross-validation figures are slightly optimistic, because the hyperparameters were tuned on part of the same data.

The numbers are saved in `results_holdout_test.csv` and `results_cross_validation.csv`.

## Run it

```bash
pip install -r requirements.txt

# Local LLMs (install Ollama from ollama.com first)
ollama pull llama3.2      # tool-calling agent
ollama pull llama3        # narrative explanation and refined risk

python train_xgboost_clinical.py   # trains and saves models/xgb_model_clinical.pkl
python evaluate_models.py          # XGBoost vs Random Forest tables
streamlit run app.py
```

## Repository layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit app: input form, risk gauge, SHAP chart, LLM explanation, agent box |
| `tools.py` | Loads the XGBoost model; input preprocessing; `predict_heart_risk`, `explain_prediction` (SHAP) |
| `heart_agent.py` | Tool-calling agent (Llama 3.2) |
| `agent.py` | Single-prompt LLM narrative and refined-risk functions (Llama 3) |
| `train_xgboost_clinical.py` | Final model training with cross-validated tuning |
| `evaluate_models.py` | Held-out and cross-validation comparison with Random Forest |
| `compare_profiles.py`, `explain_with_ollama.py`, `testing.py` | Small demo and check scripts |
| `train_clinical_only.py` | Random Forest baseline on the same features |
| `train_model*.py`, `train_*_merge.py`, `xgboost_model_training.py` | Earlier experiments: other datasets and merges. Not used by the app. |

## Changes from the first version

- Switched the app from Random Forest to the tuned XGBoost model, and added a fair comparison with Random Forest.
- Fixed input bugs: gender, fasting blood sugar and exercise angina were always read as 0, and max heart rate wasn't reaching the model.
- Corrected the explanation prompt: positive SHAP values **increase** risk.
- Added the tool-calling agent.

## Data

The main dataset is the UCI Heart Disease dataset (`data/heart_disease_uci.csv`): 920 patients from four hospitals. The target is any heart disease (`num > 0`). Other CSVs in `data/` were used only in the earlier experiments.
