import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX

# Reproducibility
np.random.seed(42)

# Time index: weekly data
dates = pd.date_range(start="2021-01-03", end="2022-12-25", freq="W")

# Hierarchy
categories = {
    "Category_1": [f"C1_P{i}" for i in range(1, 11)],
    "Category_2": [f"C2_P{i}" for i in range(1, 11)],
    "Category_3": [f"C3_P{i}" for i in range(1, 11)],
    "Category_4": [f"C4_P{i}" for i in range(1, 11)],
    "Category_5": [f"C5_P{i}" for i in range(1, 11)],
}

rows = []

for category, products in categories.items():
    for product in products:
        base_demand = np.random.uniform(50, 120)
        yearly_seasonality = 15 * np.sin(2 * np.pi * np.arange(len(dates)) / 52)
        noise = np.random.normal(0, 8, len(dates))
        demand = base_demand + yearly_seasonality + noise
        demand = np.maximum(demand, 0)

        for date, y in zip(dates, demand):
            rows.append([date, category, product, y])

df = pd.DataFrame(rows, columns=["date", "category", "product", "y"])

print("Shape:", df.shape)
print(df.head())



#Hierarchy check
# Check missing values
print(df.isnull().sum())

# Check uniqueness
print("Unique categories:", df["category"].nunique())
print("Unique products:", df["product"].nunique())

# Check time frequency
print("Date range:", df["date"].min(), "to", df["date"].max())



#Create aggregated levels
#Category-level aggregation
category_agg = (
    df.groupby(["date", "category"], as_index=False)
      .agg(y=("y", "sum"))
)

category_agg["level"] = "category"
category_agg["id"] = category_agg["category"]

#Total-level aggregation
total_agg = (
    df.groupby("date", as_index=False)
      .agg(y=("y", "sum"))
)

total_agg["level"] = "total"
total_agg["id"] = "Total"

#Product-level formatting
product_agg = df.copy()
product_agg["level"] = "product"
product_agg["id"] = product_agg["product"]

#Combine all levels
all_levels = pd.concat(
    [
        product_agg[["date", "level", "id", "y"]],
        category_agg[["date", "level", "id", "y"]],
        total_agg[["date", "level", "id", "y"]],
    ],
    ignore_index=True
)


#Train/Test/Split
split_date = df["date"].quantile(0.8)
print("Train/Test split date:", split_date)

#Create train and test sets
train_df = df[df["date"] <= split_date].copy()
test_df  = df[df["date"] > split_date].copy()

#Forecast horizon
forecast_horizon = test_df["date"].nunique()
forecast_horizon

#Function to train + forecast one series
def fit_sarima_and_forecast(y_train, horizon):
    model = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 52),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted = model.fit(disp=False)
    forecast = fitted.forecast(steps=horizon)
    return forecast

#Train models for all products
base_forecasts = []

for product in train_df["product"].unique():
    train_series = (
        train_df[train_df["product"] == product]
        .sort_values("date")
        .set_index("date")["y"]
        )
    train_series.index = pd.DatetimeIndex(train_series.index, freq="W-SUN")
    
    forecast_values = fit_sarima_and_forecast(
        y_train=train_series,
        horizon=forecast_horizon
    )
    
    forecast_dates = (
        test_df[test_df["product"] == product]
        .sort_values("date")["date"]
        .values
    )
    
    for date, y_hat in zip(forecast_dates, forecast_values):
        base_forecasts.append([date, product, y_hat])

#Store base forecasts
base_forecast_df = pd.DataFrame(
    base_forecasts,
    columns=["date", "product", "y_hat"]
)

base_forecast_df.head()


#Attach hierarchy information
product_category_map = (
    df[["product", "category"]]
    .drop_duplicates()
)

base_forecast_df = base_forecast_df.merge(
    product_category_map,
    on="product",
    how="left"
)

base_forecast_df["level"] = "product"
base_forecast_df["id"] = base_forecast_df["product"]



#Bottom-Up aggregation logic
#Product level
bottom_up_product = base_forecast_df.copy()
bottom_up_product["method"] = "BottomUp"

#Category level
bottom_up_category = (
    bottom_up_product
    .groupby(["date", "category"], as_index=False)
    .agg(y_hat=("y_hat", "sum"))
)

bottom_up_category["level"] = "category"
bottom_up_category["id"] = bottom_up_category["category"]
bottom_up_category["method"] = "BottomUp"

#Total level
bottom_up_total = (
    bottom_up_product
    .groupby("date", as_index=False)
    .agg(y_hat=("y_hat", "sum"))
)

bottom_up_total["level"] = "total"
bottom_up_total["id"] = "Total"
bottom_up_total["method"] = "BottomUp"

#Combine all Bottom-Up forecasts
bottom_up_forecasts = pd.concat(
    [
        bottom_up_product[["date", "level", "id", "y_hat", "method"]],
        bottom_up_category[["date", "level", "id", "y_hat", "method"]],
        bottom_up_total[["date", "level", "id", "y_hat", "method"]],
    ],
    ignore_index=True
)

bottom_up_forecasts.head()


#Sanity check
check_date = bottom_up_forecasts["date"].iloc[0]

total_val = bottom_up_forecasts[
    (bottom_up_forecasts["date"] == check_date) &
    (bottom_up_forecasts["level"] == "total")
]["y_hat"].values[0]

sum_categories = bottom_up_forecasts[
    (bottom_up_forecasts["date"] == check_date) &
    (bottom_up_forecasts["level"] == "category")
]["y_hat"].sum()

print("Total:", total_val)
print("Sum of categories:", sum_categories)



#MinT
#Index mappings
products = sorted(df["product"].unique())
categories = sorted(df["category"].unique())

product_to_idx = {p: i for i, p in enumerate(products)}
category_to_products = (
    df.groupby("category")["product"]
      .unique()
      .to_dict()
)

#Create S matrix
n_products = len(products)
n_categories = len(categories)
n_total = 1

S = np.zeros((n_products + n_categories + n_total, n_products))

# Product rows (identity)
for i in range(n_products):
    S[i, i] = 1

# Category rows
for i, cat in enumerate(categories):
    row_idx = n_products + i
    for prod in category_to_products[cat]:
        col_idx = product_to_idx[prod]
        S[row_idx, col_idx] = 1

# Total row
S[-1, :] = 1

print("S shape:", S.shape)

#Build base forecast matrix
#Pivot product forecasts
forecast_dates = sorted(base_forecast_df["date"].unique())

Y_hat_bottom = (
    base_forecast_df
    .pivot(index="date", columns="product", values="y_hat")
    .loc[forecast_dates, products]
)

#Compute implied base forecasts at all levels
Y_hat_all = []

for t in range(len(forecast_dates)):
    y_t = Y_hat_bottom.iloc[t].values
    Y_hat_all.append(S @ y_t)

Y_hat_all = np.array(Y_hat_all)   # (time × 56)


#Compute residuals
residuals = []

for product in products:
    train_series = (
        train_df[train_df["product"] == product]
        .sort_values("date")
        .set_index("date")["y"]
    )
    train_series.index = pd.DatetimeIndex(train_series.index, freq="W-SUN")

    fitted = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 52),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)

    resid = fitted.resid
    residuals.append(resid.values)
    
#Bottom-level covariance
residuals = np.array(residuals)
W_bottom = np.diag(np.var(residuals, axis=1))

#Full covariance
W = S @ W_bottom @ S.T

#Compute reconciliation matrix
W_inv = np.linalg.pinv(W)

P = S @ np.linalg.pinv(S.T @ W_inv @ S) @ S.T @ W_inv


#Apply MinT reconciliation
Y_hat_mint = []

for t in range(len(forecast_dates)):
    Y_hat_mint.append(P @ Y_hat_all[t])

Y_hat_mint = np.array(Y_hat_mint)

#Convert MinT forecasts to DataFrame
ids = (
    products +
    categories +
    ["Total"]
)

levels = (
    ["product"] * len(products) +
    ["category"] * len(categories) +
    ["total"]
)

mint_rows = []

for t, date in enumerate(forecast_dates):
    for i, (lvl, id_) in enumerate(zip(levels, ids)):
        mint_rows.append([
            date,
            lvl,
            id_,
            Y_hat_mint[t, i],
            "MinT"
        ])

mint_forecasts = pd.DataFrame(
    mint_rows,
    columns=["date", "level", "id", "y_hat", "method"]
)

#Sanity check
check_date = forecast_dates[0]

total_val = mint_forecasts[
    (mint_forecasts["date"] == check_date) &
    (mint_forecasts["level"] == "total")
]["y_hat"].values[0]

sum_categories = mint_forecasts[
    (mint_forecasts["date"] == check_date) &
    (mint_forecasts["level"] == "category")
]["y_hat"].sum()

print("Total:", total_val)
print("Sum of categories:", sum_categories)



#Evaluation
# Actual values at all levels
actual_product = test_df.copy()
actual_product["level"] = "product"
actual_product["id"] = actual_product["product"]

actual_category = (
    test_df.groupby(["date", "category"], as_index=False)
           .agg(y=("y", "sum"))
)
actual_category["level"] = "category"
actual_category["id"] = actual_category["category"]

actual_total = (
    test_df.groupby("date", as_index=False)
           .agg(y=("y", "sum"))
)
actual_total["level"] = "total"
actual_total["id"] = "Total"

actuals = pd.concat(
    [
        actual_product[["date", "level", "id", "y"]],
        actual_category[["date", "level", "id", "y"]],
        actual_total[["date", "level", "id", "y"]],
    ],
    ignore_index=True
)

#Prepare forecasts for comparison
base_eval = base_forecast_df.copy()
base_eval["method"] = "Base"
base_eval = base_eval[["date", "level", "id", "y_hat", "method"]]

#Combine all forecasts
all_forecasts = pd.concat(
    [base_eval, bottom_up_forecasts, mint_forecasts],
    ignore_index=True
)

#Merge forecasts with actuals
eval_df = all_forecasts.merge(
    actuals,
    on=["date", "level", "id"],
    how="left"
)

eval_df.head()

#evaluation metrics
#sMAPE
def smape(y_true, y_pred):
    return np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    ) * 100

#MASE
def mase(y_true, y_pred, y_train):
    mae = np.mean(np.abs(y_true - y_pred))
    scale = np.mean(np.abs(np.diff(y_train)))
    return mae / scale

#Compute metrics
results = []

for level in eval_df["level"].unique():
    for method in eval_df["method"].unique():

        subset = eval_df[
            (eval_df["level"] == level) &
            (eval_df["method"] == method)
        ]

        if subset.empty:
            continue

        y_true = subset["y"].values
        y_pred = subset["y_hat"].values

        # For MASE scaling, use product-level training data
        if level == "product":
            y_train = train_df["y"].values
        else:
            y_train = (
                train_df.groupby("date")["y"]
                        .sum()
                        .values
            )

        results.append([
            level,
            method,
            smape(y_true, y_pred),
            mase(y_true, y_pred, y_train)
        ])

#Results table
results_df = pd.DataFrame(
    results,
    columns=["Level", "Method", "sMAPE", "MASE"]
)

results_df.sort_values(["Level", "MASE"])


#predictin
print("Forecasting weekly demand from",
      forecast_dates[0], "to", forecast_dates[-1])

mint_forecasts[
    (mint_forecasts["level"] == "product") &
    (mint_forecasts["id"] == "C1_P1")
].head()

#final
final_predictions = mint_forecasts.copy()

final_predictions.to_csv(
    "final_reconciled_forecasts.csv",
    index=False
)
