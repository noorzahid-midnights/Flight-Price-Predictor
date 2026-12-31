"""Ask for flight details and print the predicted price."""
import joblib
import pandas as pd

bundle = joblib.load("flight_model.joblib")
model, options = bundle["model"], bundle["options"]


def choose(name, values):
    print(f"\n{name}:")
    for i, value in enumerate(values, 1):
        print(f"  {i}. {value}")
    while True:
        answer = input("Enter number: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(values):
            return values[int(answer) - 1]
        print("Invalid choice, try again.")


def number(prompt, low, high):
    while True:
        try:
            value = float(input(f"\n{prompt} ({low}-{high}): "))
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print("Invalid value, try again.")


row = {name: choose(name, values) for name, values in options.items()}
while row["destination_city"] == row["source_city"]:
    print("\nDestination must differ from source.")
    row["destination_city"] = choose("destination_city", options["destination_city"])
row["duration"] = number("Duration in hours, e.g. 2.5", 0.5, 50)
row["days_left"] = int(number("Days left before departure", 1, 49))

price = model.predict(pd.DataFrame([row]))[0]
print(f"\nPredicted price: INR {price:,.0f}")

# Real prices of similar flights in the dataset (duration and times may differ)
data = pd.read_csv("Clean_Dataset.csv")
keys = ["airline", "source_city", "destination_city", "class", "stops", "days_left"]
similar = data
for key in keys:
    similar = similar[similar[key] == row[key]]

if len(similar):
    p = similar["price"]
    print(f"\n{len(similar)} similar flights in the data:")
    print(f"  Typical (median) price: INR {p.median():,.0f}")
    print(f"  Range: INR {p.min():,.0f} to {p.max():,.0f}")
    diff = price - p.median()
    print(f"  Prediction vs median: INR {diff:+,.0f} ({diff / p.median():+.1%})")
else:
    print("\nNo similar flights in the data, so treat this prediction with extra caution.")

actual = input("\nActual price if you know it (or press Enter to skip): ").replace(",", "").strip()
if actual:
    try:
        actual = float(actual)
        error = abs(price - actual)
        print(f"Error: INR {error:,.0f} ({error / actual:.1%})")
    except (ValueError, ZeroDivisionError):
        print("That is not a valid price.")
