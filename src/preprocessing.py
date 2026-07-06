"""
preprocessing.py
-----------------
Reusable preprocessing pipeline for the Credit Card Approval dataset:
- Missing value imputation
- Categorical encoding
- Feature scaling

Returns a scikit-learn ColumnTransformer that can be reused for both
training and inference.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Approved"

CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "BankCustomer",
    "EducationLevel",
    "Ethnicity",
    "PriorDefault",
    "Employed",
    "DriversLicense",
    "Citizen",
]

NUMERICAL_COLS = [
    "Age",
    "Debt",
    "YearsEmployed",
    "CreditScore",
    "Income",
]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ]
    )
    return preprocessor


def split_features_target(df: pd.DataFrame):
    X = df[NUMERICAL_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL]
    return X, y
