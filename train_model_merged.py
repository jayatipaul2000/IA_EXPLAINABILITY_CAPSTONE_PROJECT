import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV

# -------------------------------
# Load dataset
# -------------------------------
data_path = "data/cleaned_merged_heart_dataset.csv"
data = pd.read_csv(data_path)

# -------------------------------
# Preprocessing
# -------------------------------
# Drop rows with missing values if any
data = data.dropna()

# Target is 'target', drop 'ca' as requested
X = data.drop(['target', 'ca'], axis=1)
y = data['target']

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
print("Training model on Merged Heart dataset...")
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
joblib.dump(model, "models/rf_model_merged.pkl")
# In this dataset, all columns appear numerical already
joblib.dump({}, "models/encoders_merged.pkl")

print("\nModel saved successfully as models/rf_model_merged.pkl")
