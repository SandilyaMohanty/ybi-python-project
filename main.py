# Predicting Investment Portfolio Performance
# YBI Foundation Internship Project

# Import Libraries
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report
)

# Load Dataset

df = pd.read_csv(
    "https://github.com/YBIFoundation/DeepLearning/raw/main/PredictingInvestmentPortfolioPerformance.csv"
)

# Display Data
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumns:")
print(df.columns)


# Data Information
print("\nMissing Values:")
print(df.isnull().sum())


# Handle Missing Values
df.fillna(df.mean(numeric_only=True), inplace=True)


# Convert categorical data
for col in df.select_dtypes(include="object").columns:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])

# Scenario 1: Regression
# Predict Annual Return (%)

print("\n========== Regression ==========")

X = df.drop("Annual Return (%)", axis=1)
y = df["Annual Return (%)"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


reg_model = RandomForestRegressor(
    random_state=42
)

reg_model.fit(X_train, y_train)


y_pred = reg_model.predict(X_test)


print("MAE:",
      mean_absolute_error(y_test,y_pred))

print("MSE:",
      mean_squared_error(y_test,y_pred))

print("R2 Score:",
      r2_score(y_test,y_pred))


# Scenario 2: Binary Classification
# High Return >=15%

print("\n========== Binary Classification ==========")


df["Return Binary"] = np.where(
    df["Annual Return (%)"] >= 15,
    1,
    0
)


X = df.drop(
    ["Annual Return (%)","Return Binary"],
    axis=1
)

y = df["Return Binary"]


X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)


binary_model = LogisticRegression(
    max_iter=1000
)


binary_model.fit(
    X_train,
    y_train
)


prediction = binary_model.predict(X_test)


print(
    "Accuracy:",
    accuracy_score(y_test,prediction)
)

print(
    classification_report(
        y_test,
        prediction
    )
)


# Scenario 3: Multi-Class Classification
# Low / Moderate / High

print("\n========== Multi Class Classification ==========")


def category(return_value):

    if return_value < 10:
        return 0
    
    elif return_value <=20:
        return 1
    
    else:
        return 2


df["Return Category"] = df["Annual Return (%)"].apply(category)



X = df.drop(
    ["Annual Return (%)",
     "Return Binary",
     "Return Category"],
    axis=1
)

y = df["Return Category"]


X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)


multi_model = RandomForestClassifier(
    random_state=42
)


multi_model.fit(
    X_train,
    y_train
)


prediction = multi_model.predict(
    X_test
)


print(
    "Accuracy:",
    accuracy_score(
        y_test,
        prediction
    )
)


print(
    classification_report(
        y_test,
        prediction
    )
)

# Feature Importance

importance = pd.Series(
    reg_model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind="barh",
    figsize=(8,5)
)

plt.title(
    "Feature Importance"
)

plt.show()
