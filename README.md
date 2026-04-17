# Heart Disease Risk Prediction & AI Explainability Capstone

This project is a comprehensive machine learning system designed to predict heart disease risk using various clinical datasets. It features an AI agent-driven interface with a focus on **Explainable AI (XAI)** to provide transparent and interpretable health risk assessments.

## 🚀 Features

- **Multi-Dataset Training**: Supports multiple data sources including UCI Heart Disease and Earlymed datasets.
- **Ensemble Modeling**: Utilizes Random Forest and XGBoost classifiers for robust predictions.
- **Explainable AI (XAI)**: Integrated tools to explain model decisions, making them understandable for clinical contexts.
- **Interactive Agent**: A specialized AI agent (`agent.py`) to interact with the models and provide insights.
- **Streamlit Interface**: (If `app.py` is Streamlit-based) User-friendly web interface for real-time predictions.

## 📁 Project Structure

- `app.py`: Main application entry point.
- `agent.py`: AI agent logic for handling user queries and model interaction.
- `train_*.py`: Various training scripts for different data merges and clinical features.
- `models/`: Pre-trained `.pkl` models and encoders.
- `data/`: Clinical datasets (CSV and XLS formats).
- `tools.py`: Utility functions for the agent and model processing.

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.11+
- Git

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/jayatipaul2000/IA_EXPLAINABILITY_CAPSTONE_PROJECT.git
   cd IA_EXPLAINABILITY_CAPSTONE_PROJECT
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: If requirements.txt is missing, install key libraries: streamlit, pandas, scikit-learn, xgboost, langchain)*

## 🚦 Usage

### Training the Models
You can retrain specific versions of the model using the provided scripts:
```bash
python train_model_merged.py
```

### Running the Application
To start the interactive interface:
```bash
streamlit run app.py
```

## 🧠 Explainability
The project prioritizes transparency by showing:
- Feature importance scores.
- Local explanations for individual predictions.
- Comparative profiles across different clinical scenarios.

## ⚖️ License
This project is for educational purposes as part of a Capstone project.
