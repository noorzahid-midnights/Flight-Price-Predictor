# Flight Price Prediction

## Task
Predict the price of a flight ticket (in Indian rupees) with linear regression and
random forest, and compare their errors.

## Data source
[Flight Price Prediction](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction)
by Shubham Bathwal on Kaggle, collected from the booking website Easemytrip.
It covers flights between six Indian cities. This project uses `Clean_Dataset.csv`
(300,153 rows).

## Method
- **Target:** `price`
- **Features:** airline, source city, departure time, stops, arrival time,
  destination city, class, duration, days left
- **Not used:** row number and flight code (the flight code is used only for splitting)
- **Split:** about 80% of flight codes for training and 20% for testing, so no flight
  code appears in both (`random_state=42`)
- **Encoding:** one-hot for linear regression, integer codes for random forest
- **Models:** `LinearRegression`; `RandomForestRegressor` (100 trees, at least
  3 samples per leaf)
- **Selection:** the model with the lower RMSE is saved. The test set is used for this
  choice, and no hyperparameter tuning was done.

## Results (test data)
| Model | MAE (INR) | MSE (INR²) | RMSE (INR) | MAE Economy | MAE Business |
|---|---|---|---|---|---|
| Linear regression | 4,679 | 46,450,052 | 6,815 | 2,994 | 8,532 |
| Random forest | 3,022 | 30,820,870 | 5,552 | 1,261 | 7,046 |

- **MAE:** average size of the error.
- **MSE:** average of the squared errors.
- **RMSE:** square root of MSE, in rupees. It weights large errors more than MAE does.

R² on test data: 0.94 for random forest, 0.91 for linear regression.

## Which model wins?
**Random forest, so it is the one we use.** Compared with linear regression, its MAE is
about 35% lower and its RMSE about 19% lower.

A likely reason is that flight prices do not follow simple additive rules. For example,
the effect of booking late can differ between airlines and classes. A random forest can
learn such curves and combinations, while this linear regression adds one fixed effect
per feature value.

Linear regression is still useful as a simple, fast baseline that is easier to explain.
Both models make much larger errors in rupees on business class than on economy.

## Comparing one prediction with the dataset
`predict.py` finds flights with the same airline, cities, class, stops and days left,
then shows their median price, price range and how far the prediction is from the
median. This is a consistency check, not a measure of accuracy: flight times and
duration can differ, and some of these rows may have been used in training.

## How to run

### Option 1: Google Colab (no setup)
1. Download `archive.zip` from the Kaggle link under "Data source".
2. In [Google Colab](https://colab.research.google.com/), choose **File > Open notebook > GitHub**,
   paste this repository's link and open `flight_price_prediction.ipynb`.
3. Choose **Runtime > Run all** and upload `archive.zip` when asked.
4. Answer the prediction questions by typing a number and pressing Enter.
   At the actual price question, press Enter to skip.

### Option 2: On your computer
Needs Python 3.10 or newer. Download the repository and put `Clean_Dataset.csv`
(inside `archive.zip`) in the same folder.

Windows (PowerShell or Command Prompt):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python train.py
    .venv\Scripts\python predict.py

In Git Bash, use `.venv/Scripts/python`. On macOS or Linux, create the environment
with `python3` and use `.venv/bin/python`.

| Script | What it does |
|---|---|
| `train.py` | Trains both models, prints the errors, saves `flight_model.joblib` |
| `predict.py` | Predicts a price, shows similar real prices, and compares with an actual price if you enter one |
| `check.py` | Compares predicted and actual price for 5 random test rows (or `check.py 100` for row 100) |

Run `train.py` before the other two.

## Limitations
The data is a historical snapshot, so predictions are not current fares. The model
should not be used for other cities or airlines.
