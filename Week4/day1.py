#different types of ML models:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================================================
# Load Dataset
# ======================================================

try:
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
except Exception as e:
    print("Error loading dataset:", e)
    exit()

print("=" * 60)
print("California Housing Dataset")
print("=" * 60)

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

# ======================================================
# Feature / Target Split
# ======================================================

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# ======================================================
# Train Test Split
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ======================================================
# Function to Evaluate Models
# ======================================================

def evaluate_model(name, model):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Coefficients": model.coef_
    }

# ======================================================
# Linear Regression
# ======================================================

linear = LinearRegression()

linear.fit(X_train, y_train)

linear_results = evaluate_model(
    "Linear Regression",
    linear
)

# ======================================================
# Ridge Regression
# ======================================================

ridge = Ridge(alpha=1.0)

ridge.fit(X_train, y_train)

ridge_results = evaluate_model(
    "Ridge Regression",
    ridge
)

# ======================================================
# Lasso Regression
# ======================================================

lasso = Lasso(alpha=0.01)

lasso.fit(X_train, y_train)

lasso_results = evaluate_model(
    "Lasso Regression",
    lasso
)

# ======================================================
# Compare Results
# ======================================================

comparison = pd.DataFrame([
    {
        "Model": linear_results["Model"],
        "MAE": linear_results["MAE"],
        "RMSE": linear_results["RMSE"],
        "R2": linear_results["R2"]
    },
    {
        "Model": ridge_results["Model"],
        "MAE": ridge_results["MAE"],
        "RMSE": ridge_results["RMSE"],
        "R2": ridge_results["R2"]
    },
    {
        "Model": lasso_results["Model"],
        "MAE": lasso_results["MAE"],
        "RMSE": lasso_results["RMSE"],
        "R2": lasso_results["R2"]
    }
])

print("\n")
print("=" * 60)
print("Model Comparison")
print("=" * 60)

print(comparison)

# ======================================================
# Show Learned Equations
# ======================================================

print("\n")
print("=" * 60)
print("Linear Regression Parameters")
print("=" * 60)

print("Intercept:")
print(linear.intercept_)

print("\nCoefficients:")

for feature, coef in zip(X.columns, linear.coef_):
    print(f"{feature:15s} : {coef:.5f}")

# ======================================================
# Coefficient Visualization
# ======================================================

plt.figure(figsize=(12,6))

x = np.arange(len(X.columns))

width = 0.25

plt.bar(
    x-width,
    linear.coef_,
    width,
    label="Linear"
)

plt.bar(
    x,
    ridge.coef_,
    width,
    label="Ridge"
)

plt.bar(
    x+width,
    lasso.coef_,
    width,
    label="Lasso"
)

plt.xticks(x, X.columns, rotation=45)

plt.ylabel("Coefficient Value")

plt.title("Comparison of Regression Coefficients")

plt.legend()

plt.tight_layout()

plt.show()

# ======================================================
# Hyperparameter Tuning
# ======================================================

print("\n")
print("=" * 60)
print("Ridge Hyperparameter Tuning")
print("=" * 60)

alphas = [0.01, 0.1, 1, 10, 100]

best_score = -999

best_alpha = None

for alpha in alphas:

    model = Ridge(alpha=alpha)

    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)

    print(f"Alpha = {alpha:<6}  R² = {score:.4f}")

    if score > best_score:
        best_score = score
        best_alpha = alpha

print("\nBest Alpha:", best_alpha)

# ======================================================
# Predict New House Price
# ======================================================

print("\n")
print("=" * 60)
print("Prediction Example")
print("=" * 60)

sample = X.iloc[[0]]

prediction = linear.predict(sample)

print("Predicted House Value :", prediction[0])
print("Actual House Value    :", y.iloc[0])
