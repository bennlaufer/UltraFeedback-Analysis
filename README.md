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

This downloads the 6 source files (and verifies them):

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
data/                  # raw JSONL (gitignored, download via script)
scripts/
  download_data.sh     # downloads + verifies the dataset from Hugging Face
```

## Reference

- Paper: https://arxiv.org/abs/2310.01377
- Code: https://github.com/thunlp/UltraFeedback
