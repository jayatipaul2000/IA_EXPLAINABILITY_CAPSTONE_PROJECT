import pandas as pd
import joblib
import os
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load dataset
# -------------------------------
data = pd.read_csv("data/heart_disease_uci.csv")

# -------------------------------
# Target conversion
# -------------------------------
data['num'] = data['num'].apply(lambda x: 1 if x > 0 else 0)

# -------------------------------
# Fix invalid values
# -------------------------------
data['chol'] = data['chol'].replace(0, pd.NA)
data['trestbps'] = data['trestbps'].replace(0, pd.NA)

# -------------------------------
# Convert TRUE/FALSE
# -------------------------------
data['fbs'] = data['fbs'].map({'TRUE': 1, 'FALSE': 0})
data['exang'] = data['exang'].map({'TRUE': 1, 'FALSE': 0})

# -------------------------------
# Handle missing values
# -------------------------------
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

#Force Numeric Type
for col in ['trestbps', 'chol', 'thalch', 'oldpeak']:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# -------------------------------
# Encoding
# -------------------------------
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# Drop unnecessary
data = data.drop(columns=['id', 'dataset'])

# -------------------------------
# Split
# -------------------------------
X = data.drop('num', axis=1)
y = data['num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# XGBoost Model + Grid Search
# -------------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid = GridSearchCV(
    XGBClassifier(
        eval_metric='logloss',
        random_state=42
    ),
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
joblib.dump(model, "models/rf_model.pkl")   # keep same name (important)
joblib.dump(encoders, "models/encoders.pkl")

print("\nModel saved successfully.")

# -------------------------------
# Check
# -------------------------------
print("\nSample Data:")
print(X.head())