"""Train linear regression and random forest, compare them, save the better one."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

CATEGORICAL = ["airline", "source_city", "departure_time", "stops",
               "arrival_time", "destination_city", "class"]
NUMERIC = ["duration", "days_left"]

df = pd.read_csv("Clean_Dataset.csv")
X, y = df[CATEGORICAL + NUMERIC], df["price"]

# A flight code is never in both training and testing data
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train, test = next(splitter.split(X, y, groups=df["flight"]))

models = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(
        n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=42),
}

fitted, scores = {}, {}
for name, model in models.items():
    print(f"Training {name}...")
    # Linear regression needs one-hot columns; trees train much faster on integer codes
    encoder = (OneHotEncoder(handle_unknown="ignore") if name == "Linear regression"
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    prep = ColumnTransformer(
        [("cat", encoder, CATEGORICAL)],
        remainder="passthrough")
    pipe = Pipeline([("prep", prep), ("model", model)]).fit(X.iloc[train], y.iloc[train])
    pred = pipe.predict(X.iloc[test])
    fitted[name] = pipe
    scores[name] = {"MAE": mean_absolute_error(y.iloc[test], pred),
                    "RMSE": root_mean_squared_error(y.iloc[test], pred)}
    for cls in ["Economy", "Business"]:
        mask = (X.iloc[test]["class"] == cls).to_numpy()
        scores[name][f"MAE {cls}"] = mean_absolute_error(y.iloc[test][mask], pred[mask])

table = pd.DataFrame(scores).T.round(0)
print("\n", table.to_string())

best = table["RMSE"].idxmin()
options = {c: sorted(df[c].unique()) for c in CATEGORICAL}
joblib.dump({"model": fitted[best], "options": options}, "flight_model.joblib", compress=3)
print(f"\nSaved {best} to flight_model.joblib")
