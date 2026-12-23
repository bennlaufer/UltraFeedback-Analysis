# UltraFeedback Analysis

Analysis of LLM output quality and safety using the
[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) dataset
(OpenBMB, MIT license): 64k prompts from 6 sources, each with 4 responses from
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

Each line is one instruction with its 4 model completions and GPT-4
annotations. Full schema:
[dataset card](https://huggingface.co/datasets/openbmb/UltraFeedback).

## Structure

```
data/                  # raw JSONL and derived Parquet (gitignored)
scripts/
  download_data.sh     # downloads + verifies the dataset from Hugging Face
  build_dataset.py     # flattens completions into data/completions.parquet
```

## Reference

- Paper: https://arxiv.org/abs/2310.01377
- Code: https://github.com/thunlp/UltraFeedback

## Runnable Python analysis

The Python scripts convert the notebooks on main and the existing notebook
pipeline. The original notebooks remain as references; the pipeline versions
are in `notebooks/pipeline/`. Run commands from the repository root. Set up an
isolated environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./scripts/download_data.sh
python scripts/build_dataset.py
```

The tokenizers may download their encoding files on first use. To show the
exploration and main notebook's prompt-level token counts and summary:

```bash
python scripts/explore.py
python scripts/prompt_tokens.py
```

Run the pipeline stages in order, each in a fresh process:

```bash
python scripts/data_prep.py
python scripts/feature_engineering.py
python scripts/model_prep.py
python scripts/model_build.py
```

Data preparation reads `data/completions.parquet`, averages numeric completion
fields by instruction and writes `data/data_prep.parquet`. Feature engineering
reads that file and writes `data/feature_engineering.parquet`. Model preparation
selects three columns into `data/model_ready.parquet`. As in the original
notebook, model build reads `data/feature_engineering.parquet` instead of
`data/model_ready.parquet`, and prints five-fold linear-regression scores.
All data and generated parquet files remain untracked.
