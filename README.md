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

After downloading, the first analysis notebook builds the flat completion-level
Parquet dataset, `analysis/01-build-dataset.ipynb`.

It writes `data/completions.parquet`, with one row per model completion. The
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
data/                        # raw JSONL and derived Parquet (gitignored)
sample/                      # 20 lines per source file, used by the gate
vendor/tiktoken/              # tiktoken encodings, read offline by notebooks 03 and 05
analysis/                    # seven notebooks, one per stage, outputs saved
  01-build-dataset.ipynb
  02-explore.ipynb
  03-prompt-tokens.ipynb
  04-data-prep.ipynb
  05-feature-engineering.ipynb
  06-model-prep.ipynb
  07-model-build.ipynb
scripts/
  download_data.sh           # downloads + verifies the dataset from Hugging Face
tests/
  test_notebooks.py          # gate: format, cell order, saved outputs, fresh-kernel run on sample
  execute_notebooks.py       # runs the seven notebooks in place and saves their outputs
```

## Reference

- Paper: https://arxiv.org/abs/2310.01377
- Code: https://github.com/thunlp/UltraFeedback

## Analysis notebooks

The notebooks replace the earlier analysis scripts. The original notebooks at
the repository root and the pipeline versions in `notebooks/pipeline/` remain as
references. Run commands from the repository root. The code was run with
Python 3.14.7. Set up an isolated environment with the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./scripts/download_data.sh
```

Run the seven notebooks in order, each in a fresh `python3` kernel, and save
their outputs into the notebook files. This needs the full data in `data/`:

```bash
python tests/execute_notebooks.py
```

The gate checks each notebook's format, cell order, saved outputs, text-only
outputs, size and absolute paths, then runs all seven in fresh kernels on the
committed sample. It runs in a scratch copy of the repository root, so `data/`
is not touched:

```bash
python -m pytest tests/test_notebooks.py
```

The two tiktoken encodings (`cl100k_base`, `o200k_base`) are committed under
`vendor/tiktoken/`, so the notebooks and the gate run offline. After changing
the tiktoken version, delete `vendor/tiktoken/` and run the notebooks once with
network access: tiktoken fetches the encodings back into that folder.

Raw data and generated Parquet files remain untracked. The `sample/` folder is
committed only for the gate.
