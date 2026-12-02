import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load dataset
# -------------------------------
data_path = "data/heart_disease_risk_dataset_earlymed.csv"
data = pd.read_csv(data_path)

# -------------------------------
# Preprocessing
# -------------------------------
# Drop rows with missing values if any
data = data.dropna()

# Features and target
X = data.drop('Heart_Risk', axis=1)
y = data['Heart_Risk']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Grid Search
# -------------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid,
    cv=5,
    n_jobs=-1
)

# Train
print("Training model on EarlyMed dataset...")
grid.fit(X_train, y_train)

# Best model
model = grid.best_estimator_

print("\nBest Parameters:", grid.best_params_)

# -------------------------------
# Evaluate
# -------------------------------
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# -------------------------------
# Save model
# -------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/rf_model_earlymed.pkl")
# Note: EarlyMed doesn't seem to have string categories in the sample I saw (all 0.0/1.0), 
# but if it did, we'd save encoders. For now, we save an empty dict or similar if needed by tools.py.
joblib.dump({}, "models/encoders_earlymed.pkl")

print("\nModel saved successfully as models/rf_model_earlymed.pkl")
