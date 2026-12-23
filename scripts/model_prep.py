"""Runnable conversion of the pipeline notebook."""

import pandas as pd

df = pd.read_parquet("data/feature_engineering.parquet")

df = df[["sentence_count", "n_tokens_o200k", "overall_score"]]

df.to_parquet("data/model_ready.parquet", engine = "pyarrow", index=False)
