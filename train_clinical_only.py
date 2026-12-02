import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Load UCI (The reliable clinical dataset)
df = pd.read_csv('data/heart_disease_uci.csv')

# 2. Preprocess
df['target'] = (df['num'] > 0).astype(int)

# Map clinical strings to numbers
cp_map = {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3}
df['cp'] = df['cp'].map(cp_map).fillna(0)

restecg_map = {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2}
df['restecg'] = df['restecg'].map(restecg_map).fillna(0)

slope_map = {"upsloping": 0, "flat": 1, "downsloping": 2}
df['slope'] = df['slope'].map(slope_map).fillna(1)

thal_map = {"normal": 1, "fixed defect": 2, "reversable defect": 3}
df['thal'] = df['thal'].map(thal_map).fillna(2)

df['sex'] = df['sex'].map({'Male': 1, 'Female': 0}).fillna(1)
df['fbs'] = df['fbs'].map({True: 1, False: 0}).fillna(0)
df['exang'] = df['exang'].map({True: 1, False: 0}).fillna(0)

# Fill clinical NaNs with medians
cols_to_fill = ['trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
for col in cols_to_fill:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

# Select ONLY clinical features
features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
X = df[features]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

print(f"Clinical Model Accuracy: {model.score(X_test, y_test)*100:.2f}%")

# Save
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/rf_model_clinical.pkl")
joblib.dump(features, "models/clinical_features.pkl")

print("UCI Clinical Model saved successfully.")
