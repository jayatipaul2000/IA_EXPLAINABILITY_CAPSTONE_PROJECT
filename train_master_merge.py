import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load Datasets
df_early = pd.read_csv('data/heart_disease_risk_dataset_earlymed.csv')
df_uci = pd.read_csv('data/heart_disease_uci.csv')

# 2. Standardize UCI
df_uci['Heart_Risk'] = (df_uci['num'] > 0).astype(float)
df_uci['Age'] = df_uci['age']
df_uci['Gender'] = df_uci['sex'].map({'Male': 1.0, 'Female': 0.0, 1: 1.0, 0: 0.0}).fillna(1.0)
df_uci['Chest_Pain'] = df_uci['cp'].map({
    'typical angina': 1.0, 'atypical angina': 1.0, 'non-anginal': 1.0, 'asymptomatic': 0.0,
    0: 1.0, 1: 1.0, 2: 1.0, 3: 0.0
}).fillna(0.0)

# 3. Merge
combined = pd.concat([df_early, df_uci], axis=0, ignore_index=True)
cols_to_drop = ['id', 'dataset', 'age', 'sex', 'num', 'cp']
combined = combined.drop(columns=[c for c in cols_to_drop if c in combined.columns])

# 4. Handle Missing and Types
# Force symptoms to numeric
symptom_cols = [
    'Shortness_of_Breath', 'Fatigue', 'Palpitations', 'Dizziness', 'Swelling', 
    'Pain_Arms_Jaw_Back', 'Cold_Sweats_Nausea', 'High_BP', 'High_Cholesterol', 
    'Diabetes', 'Smoking', 'Obesity', 'Sedentary_Lifestyle', 'Family_History', 'Chronic_Stress'
]
for col in symptom_cols:
    combined[col] = pd.to_numeric(combined[col], errors='coerce').fillna(0.0)

# Fill others and encode
encoders = {}
for col in combined.columns:
    if col == 'Heart_Risk': continue
    
    # Try converting to numeric
    temp_numeric = pd.to_numeric(combined[col], errors='coerce')
    
    if temp_numeric.isna().sum() < (len(combined) * 0.5): # If mostly numeric
        combined[col] = temp_numeric.fillna(temp_numeric.median() if not temp_numeric.isna().all() else 0.0)
    else: # Mostly categorical or strings
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        encoders[col] = le

# Ensure no NaNs left
combined = combined.fillna(0)

# 6. Train Model
X = combined.drop('Heart_Risk', axis=1)
y = combined['Heart_Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training on merged dataset: {len(combined)} rows, {len(X.columns)} features.")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Master Merged Model Accuracy: {accuracy*100:.2f}%")

# 7. Save
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/rf_model_master.pkl")
joblib.dump(X.columns.tolist(), "models/master_features.pkl")
joblib.dump(encoders, "models/master_encoders.pkl")

print("Model saved as models/rf_model_master.pkl")
