import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Features used for the initial production estimation model
NUMERICAL_FEATURES = [
    "crop_year",
    "area"
]

CATEGORICAL_FEATURES = [
    "state",
    "district",
    "season",
    "crop"
]


def build_preprocessor():
    """
    Build a reusable preprocessing pipeline.

    Numerical:
        Missing values -> Median
        Scaling -> StandardScaler

    Categorical:
        Missing values -> Most frequent
        Encoding -> OneHotEncoder
    """

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor
