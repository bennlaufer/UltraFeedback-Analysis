"""Show the exploration results from both notebook versions."""

import pandas as pd


def main():
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    df = pd.read_parquet("data/completions.parquet")
    print("First two completions:")
    print(df.head(2))
    print("Columns:")
    print(df.columns)
    print("Mean truthfulness by model:")
    print(df.groupby("model")["rating_truthfulness"].mean())


if __name__ == "__main__":
    main()
