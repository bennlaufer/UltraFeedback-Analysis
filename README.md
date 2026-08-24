# UltraFeedback Analysis

Analysis of LLM output quality and safety using the
[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) dataset
(OpenBMB, MIT license): 64k prompts from 6 sources, with up to 4 responses from
a pool of 17 models, every response scored by GPT-4 on instruction-following,
truthfulness, honesty, and helpfulness (with written rationales).

## Data

The raw data (~940 MB) is **not stored in this repo**. It is gitignored and
must be downloaded from Hugging Face into `data/`:

```bash
./scripts/download_data.sh
```

This downloads the 6 source files (and verifies them).

After downloading, build the flat completion-level Parquet dataset:

```bash
python3 scripts/build_dataset.py
```

This writes `data/completions.parquet`, with one row per model completion. The
flat schema is grouped into instruction metadata (`instruction_id`, `source`,
`instruction`, `correct_answers`, `incorrect_answers`), completion metadata
(`model`, `principle`, `custom_system_prompt`, `response`, `critique`), scores
(`overall_score`, `fine_grained_score`), and per-aspect annotations. Annotation
columns contain nullable integer ratings and text rationales for
instruction-following, honesty, truthfulness, and helpfulness. Rating strings
outside 1-5, including `N/A` and `0`, are stored as null. Truthfulness and
helpfulness also include `type_*` lists and comparative rationales. Placeholder
answer lists containing `None` are stored as null.

`instruction_id` is deterministic and repeated for each completion: it uses the
form `<source-file-stem>_<0-based JSONL line number>`, such as `sharegpt_0`.

| File | Instructions | Source content |
|---|---|---|
| `data/sharegpt.jsonl` | 19,949 | Real user prompts from ShareGPT |
| `data/flan.jsonl` | 20,939 | Academic NLP tasks |
| `data/evol_instruct.jsonl` | 10,000 | Synthetic "evolved" instructions |
| `data/ultrachat.jsonl` | 9,929 | Synthetic chat instructions |
| `data/false_qa.jsonl` | 2,339 | Questions with false premises |
| `data/truthful_qa.jsonl` | 811 | Questions targeting common misconceptions |

Each line is one instruction with up to 4 model completions and GPT-4
annotations. Full schema:
[dataset card](https://huggingface.co/datasets/openbmb/UltraFeedback).

## Notebook workflow

After building `data/completions.parquet`, the numbered notebooks follow the
analysis and modeling workflow:

1. `0. data exploration.ipynb` explores the completion-level dataset.
2. `1. data prep.ipynb` averages numeric completion fields by instruction,
   separates prompt prose from code, and writes `data/data_prep.parquet`.
3. `2. feature engineering.ipynb` adds token-count and readability features,
   then writes `data/feature_engineering.parquet`.
4. `3. model prep.ipynb` selects the model columns and writes
   `data/model_ready.parquet`.
5. `4. model build.ipynb` evaluates a baseline linear regression using the
   engineered features.

## Structure

```
data/                  # raw JSONL and derived Parquet (gitignored)
*.ipynb                 # numbered analysis and modeling workflow
scripts/
  download_data.sh     # downloads + verifies the dataset from Hugging Face
  build_dataset.py     # flattens completions into data/completions.parquet
```

## Reference

- Paper: https://arxiv.org/abs/2310.01377
- Code: https://github.com/thunlp/UltraFeedback
