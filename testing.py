import pandas as pd

# Load dataset
data = pd.read_csv(r"G:\My Drive\NITC\S2\CS6312E - Intelligent Agent\Project\data\heart_disease_uci.csv")

# Loop through each column
for col in data.columns:
    print(f"\nColumn: {col}")
    print("-" * 40)
    
    # Count of each value (including NaN)
    print(data[col].value_counts(dropna=False))