"""Runnable conversion of the pipeline notebook."""

import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate

df = pd.read_parquet("data/feature_engineering.parquet")

print(df)

X = df[[
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "gunning_fog",
    "sentence_count",
    "word_count",
    "difficult_words",
    "n_tokens_o200k",
]]
y = df["overall_score"]

results = cross_validate(
    LinearRegression(),
    X,
    y,
    cv=5,
    scoring=["r2", "neg_mean_absolute_error"]
)

print(
    f"R²: {results['test_r2'].mean():.3f}\n"
    f"MAE: {-results['test_neg_mean_absolute_error'].mean():.3f}"
)
