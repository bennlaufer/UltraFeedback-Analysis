"""Runnable conversion of the pipeline notebook."""

import pandas as pd
import re

df = (
    pd.read_parquet("data/completions.parquet")
        .groupby(
            ["instruction_id", "source", "instruction"],
            as_index=False
        )
        .mean(numeric_only=True)
)

print(df)

FENCED_CODE_RE = re.compile(
    r"```[^\n`]*\n?(.*?)(?:```|$)",
    flags=re.DOTALL
)

INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def split_prompt(text):
    if pd.isna(text):
        text = ""
    else:
        text = str(text)

    fenced_code = FENCED_CODE_RE.findall(text)

    without_fenced_code = FENCED_CODE_RE.sub(" ", text)

    inline_code = INLINE_CODE_RE.findall(without_fenced_code)
    prose = INLINE_CODE_RE.sub(" ", without_fenced_code)

    code = "\n".join(fenced_code + inline_code)

    prose = re.sub(r"[ \t]+", " ", prose).strip()
    code = code.strip()

    return pd.Series({
        "prompt_prose": prose,
        "prompt_code": code,
        "has_code": bool(code),
        "fenced_block_count": len(fenced_code),
        "inline_code_count": len(inline_code),
        "code_chars": len(code),
        "prose_chars": len(prose),
        "code_fraction": len(code) / max(len(text), 1),
    })


prompt_parts = df["instruction"].apply(split_prompt)
df = pd.concat([df, prompt_parts], axis=1)

df.to_parquet("data/data_prep.parquet", engine = "pyarrow", index=False)
