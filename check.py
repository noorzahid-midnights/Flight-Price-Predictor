"""Compare predicted and actual price for rows of the dataset.

Usage:
    python check.py 100          # one row
    python check.py 100 5000     # several rows
    python check.py              # 5 random test rows
"""
import sys

import joblib
import pandas as pd

bundle = joblib.load("flight_model.joblib")
model = bundle["model"]
test_rows = set(bundle["test_rows"])
df = pd.read_csv("Clean_Dataset.csv")

if len(sys.argv) > 1:
    rows = [int(a) for a in sys.argv[1:]]
else:
    rows = pd.Series(sorted(test_rows)).sample(5).tolist()

for i in rows:
    if not 0 <= i < len(df):
        print(f"Row {i} does not exist (use 0 to {len(df) - 1}).")
        continue
    row = df.iloc[[i]]
    actual = row["price"].iloc[0]
    predicted = model.predict(row[list(model.feature_names_in_)])[0]
    error = predicted - actual
    print(f"\nRow {i} ({'test' if i in test_rows else 'TRAINING'} data)")
    print(row.drop(columns=["Unnamed: 0", "price"]).T.to_string(header=False))
    print(f"Actual price:    INR {actual:,.0f}")
    print(f"Predicted price: INR {predicted:,.0f}")
    print(f"Error:           INR {error:+,.0f} ({abs(error) / actual:.1%})")
    print(f"Squared error:   {error ** 2:,.0f}")
