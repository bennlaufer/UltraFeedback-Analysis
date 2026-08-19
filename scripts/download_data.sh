#!/usr/bin/env bash
# Downloads the UltraFeedback dataset from Hugging Face into data/.
# Source: https://huggingface.co/datasets/openbmb/UltraFeedback (MIT license)
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data

BASE="https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/main"
FILES="evol_instruct false_qa flan sharegpt truthful_qa ultrachat"

for f in $FILES; do
  echo "Downloading $f.jsonl ..."
  curl -sSL -o "data/$f.jsonl" "$BASE/$f.jsonl"
done

echo "Verifying ..."
EXPECTED="evol_instruct.jsonl:10000 false_qa.jsonl:2339 flan.jsonl:20939 sharegpt.jsonl:19949 truthful_qa.jsonl:811 ultrachat.jsonl:9929"
for pair in $EXPECTED; do
  f="${pair%%:*}"; want="${pair##*:}"
  got=$(wc -l < "data/$f" | tr -d ' ')
  if [ "$got" != "$want" ]; then
    echo "FAIL: data/$f has $got lines, expected $want" >&2
    exit 1
  fi
  echo "OK: data/$f ($got instructions)"
done

echo "Done. $(du -sh data | cut -f1) downloaded to data/"
