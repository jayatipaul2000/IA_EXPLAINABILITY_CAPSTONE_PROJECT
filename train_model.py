import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load dataset
# -------------------------------
data = pd.read_csv("data/heart_disease_uci.csv")

# -------------------------------
# Fix target (binary classification)
# -------------------------------
data['num'] = data['num'].apply(lambda x: 1 if x > 0 else 0)

# -------------------------------
# Fix invalid values
# -------------------------------
data['chol'] = data['chol'].replace(0, pd.NA)
data['trestbps'] = data['trestbps'].replace(0, pd.NA)

# -------------------------------
# Convert TRUE/FALSE → 1/0
# -------------------------------
data['fbs'] = data['fbs'].map({'TRUE': 1, 'FALSE': 0})
data['exang'] = data['exang'].map({'TRUE': 1, 'FALSE': 0})

# -------------------------------
# Handle missing values (CORRECT WAY)
# -------------------------------

# Binary
data['fbs'] = data['fbs'].fillna(0)
data['exang'] = data['exang'].fillna(0)

# Drop highly missing columns
data = data.drop(columns=['ca', 'thal'])

# Categorical
categorical_cols = ['sex', 'cp', 'restecg', 'slope']

for col in categorical_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

# Numerical
numerical_cols = ['trestbps', 'chol', 'thalch', 'oldpeak']

for col in numerical_cols:
    data[col] = data[col].fillna(data[col].median())

# -------------------------------
# Encode categorical columns
# -------------------------------
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# -------------------------------
# Drop unnecessary columns
# -------------------------------
data = data.drop(columns=['id', 'dataset'])

# -------------------------------
# Final check (VERY IMPORTANT)
# -------------------------------
print("\nMissing Values Check BEFORE TRAINING:")
print(data.isnull().sum())

# -------------------------------
# Split dataset
# -------------------------------
X = data.drop('num', axis=1)
y = data['num']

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
joblib.dump(model, "models/rf_model.pkl")
joblib.dump(encoders, "models/encoders.pkl")

print("\nModel saved successfully.")

# -------------------------------
# Sample output
# -------------------------------
print("\nSample Data:")
print(X.head())