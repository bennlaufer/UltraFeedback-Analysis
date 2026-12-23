"""Runnable conversion of the pipeline notebook."""

import pandas as pd
import tiktoken
import textstat

df = (
    pd.read_parquet("data/data_prep.parquet")
)

texts = df['instruction'].fillna('').tolist()
cl100k = tiktoken.get_encoding('cl100k_base')
o200k = tiktoken.get_encoding('o200k_base')
df['n_tokens_cl100k'] = [
    len(cl100k.encode(text, disallowed_special=())) for text in texts
]
df['n_tokens_o200k'] = [
    len(o200k.encode(text, disallowed_special=())) for text in texts
]

texts = df["prompt_prose"].fillna("").astype(str)

df["flesch_reading_ease"] = texts.map(textstat.flesch_reading_ease)
df["flesch_kincaid_grade"] = texts.map(textstat.flesch_kincaid_grade)
df["gunning_fog"] = texts.map(textstat.gunning_fog)
df["sentence_count"] = texts.map(textstat.sentence_count)
df["word_count"] = texts.map(textstat.lexicon_count)
df["difficult_words"] = texts.map(textstat.difficult_words)

df = df[[
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "gunning_fog",
    "sentence_count",
    "word_count",
    "difficult_words",
    "n_tokens_o200k",
    "overall_score",
]]

df.to_parquet("data/feature_engineering.parquet", engine = "pyarrow", index=False)
