import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load Datasets
df_clean = pd.read_csv('data/cleaned_merged_heart_dataset.csv')
df_early = pd.read_csv('data/heart_disease_risk_dataset_earlymed.csv')

# 2. Harmonize df_clean to match EarlyMed structure
# Features in clean: age,sex,cp,trestbps,chol,fbs,restecg,thalachh,exang,oldpeak,slope,ca,thal,target
df_clean = df_clean.rename(columns={
    'target': 'Heart_Risk',
    'age': 'Age',
    'sex': 'Gender',
    'thalachh': 'thalachh'
})

# Map clean cp (0-3) to EarlyMed Chest_Pain (0-1)
# Typically cp > 0 indicates some form of angina/pain
df_clean['Chest_Pain'] = (df_clean['cp'] > 0).astype(float)

# 3. Merge
combined = pd.concat([df_early, df_clean], axis=0, ignore_index=True)

# Drop redundant column
if 'cp' in combined.columns:
    combined = combined.drop(columns=['cp'])

# 4. Handle Missing Values
clinical_cols = ['trestbps', 'chol', 'thalachh', 'oldpeak', 'ca', 'thal', 'fbs', 'restecg', 'exang', 'slope']
symptom_cols = [
    'Shortness_of_Breath', 'Fatigue', 'Palpitations', 'Dizziness', 'Swelling', 
    'Pain_Arms_Jaw_Back', 'Cold_Sweats_Nausea', 'High_BP', 'High_Cholesterol', 
    'Diabetes', 'Smoking', 'Obesity', 'Sedentary_Lifestyle', 'Family_History', 'Chronic_Stress'
]

for col in symptom_cols:
    combined[col] = pd.to_numeric(combined[col], errors='coerce').fillna(0.0)

for col in clinical_cols:
    if col in combined.columns:
        # Fill numeric with median, others with mode
        temp_numeric = pd.to_numeric(combined[col], errors='coerce')
        if temp_numeric.isna().sum() < (len(combined) * 0.5):
            combined[col] = temp_numeric.fillna(temp_numeric.median() if not temp_numeric.isna().all() else 0.0)
        else:
            combined[col] = combined[col].fillna(combined[col].mode()[0])

# 5. Label Encoding for remaining string columns
encoders = {}
for col in combined.columns:
    if col == 'Heart_Risk': continue
    if combined[col].dtype == 'object':
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        encoders[col] = le

# 6. Train Model
X = combined.drop('Heart_Risk', axis=1)
y = combined['Heart_Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training on merged dataset (Cleaned + EarlyMed): {len(combined)} rows, {len(X.columns)} features.")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"New Merged Model Accuracy: {accuracy*100:.2f}%")

# 7. Save
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/rf_model_master.pkl")
joblib.dump(X.columns.tolist(), "models/master_features.pkl")
joblib.dump(encoders, "models/master_encoders.pkl")

print("Model saved as models/rf_model_master.pkl")
