#!/usr/bin/env bash
set -euo pipefail

# Run a standalone documentation-agent judge evaluation for May 2026.
#
# Defaults are set for the full May 1-29 date range. Override settings with
# environment variables, for example:
#
#   LIMIT=25 RUN_LLM=1 bash run_may_2026_judge_eval.sh
#   LIMIT=all MODEL=openai:gpt-4o bash run_may_2026_judge_eval.sh
#
# Set RUN_LLM=0 to only generate filtered/preprocessed/enriched inputs and a
# preview prompt without calling the model.

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$PROJECT_ROOT"

export PYENV_VERSION="${PYENV_VERSION:-langchain_py3.13.5}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$PROJECT_ROOT/.cache/pycache}"

SOURCE_FILE="${SOURCE_FILE:-$PROJECT_ROOT/PreProcessed/pre_processed_2025-11-02_to_2026-05-29.json}"
START_DATE="${START_DATE:-2026-05-01}"
END_DATE_EXCLUSIVE="${END_DATE_EXCLUSIVE:-2026-05-30}"
MODEL="${MODEL:-openai:gpt-4o}"
LIMIT="${LIMIT:-all}"
RUN_LLM="${RUN_LLM:-1}"
REFRESH_DOCS="${REFRESH_DOCS:-0}"
MAX_EXCERPT_CHARS="${MAX_EXCERPT_CHARS:-8000}"
RUN_NAME="${RUN_NAME:-may_2026_judge_eval_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/runs/$RUN_NAME}"
CACHE_FILE="${CACHE_FILE:-$PROJECT_ROOT/.cache/docs_pages.json}"

MAY_RAW="$RUN_DIR/may_2026_raw.json"
MAY_URL_PROCESSED="$RUN_DIR/may_2026_raw_url_processed.json"
MAY_ENRICHED="$RUN_DIR/may_2026_enriched.json"
PREVIEW_FILE="$RUN_DIR/judge_preview_first_record.txt"
JUDGE_OUTPUT="$RUN_DIR/judge_outputs.jsonl"
SUMMARY_FILE="$RUN_DIR/run_summary.txt"

mkdir -p "$RUN_DIR"

echo "EvalMint May 2026 judge eval"
echo "Project: $PROJECT_ROOT"
echo "Source: $SOURCE_FILE"
echo "Run dir: $RUN_DIR"
echo "Model: $MODEL"
echo "Limit: $LIMIT"
echo "Run LLM: $RUN_LLM"

python - "$SOURCE_FILE" "$MAY_RAW" "$START_DATE" "$END_DATE_EXCLUSIVE" <<'PY'
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from tools.process_urls import load_records, write_records


def parse_datetime(value: str) -> datetime:
    text = value.strip()
    if "T" not in text:
        text = f"{text}T00:00:00+00:00"
    elif text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


source_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
start = parse_datetime(sys.argv[3])
end = parse_datetime(sys.argv[4])

records = load_records(source_path)
filtered = []
for record in records:
    timestamp = record.get("timestamp")
    if not timestamp:
        continue
    try:
        record_time = parse_datetime(timestamp)
    except ValueError:
        continue
    if start <= record_time < end:
        filtered.append(record)

write_records(output_path, filtered)
print(f"Filtered {len(filtered)} May records from {len(records)} total records.")
PY

TOTAL_MAY_RECORDS="$(python - "$MAY_RAW" <<'PY'
import json
import sys
print(len(json.load(open(sys.argv[1], encoding="utf-8"))))
PY
)"

if [[ "$TOTAL_MAY_RECORDS" == "0" ]]; then
  echo "No records found for $START_DATE to $END_DATE_EXCLUSIVE."
  exit 1
fi

if [[ "$LIMIT" == "all" ]]; then
  JUDGE_LIMIT="$TOTAL_MAY_RECORDS"
else
  JUDGE_LIMIT="$LIMIT"
fi

echo "May records: $TOTAL_MAY_RECORDS"
echo "Judge limit: $JUDGE_LIMIT"

python tools/process_urls.py \
  --input "$MAY_RAW" \
  --output-dir "$RUN_DIR" \
  --suffix "_url_processed"

ENRICH_ARGS=(
  --input "$MAY_URL_PROCESSED"
  --output "$MAY_ENRICHED"
  --cache "$CACHE_FILE"
  --max-excerpt-chars "$MAX_EXCERPT_CHARS"
)

if [[ "$LIMIT" != "all" ]]; then
  ENRICH_ARGS+=(--limit "$LIMIT")
fi

if [[ "$REFRESH_DOCS" == "1" ]]; then
  ENRICH_ARGS+=(--refresh)
fi

python tools/enrich_sources.py "${ENRICH_ARGS[@]}"

python judge.py \
  --dataset "$MAY_ENRICHED" \
  --preview \
  --limit 1 \
  > "$PREVIEW_FILE"

if [[ "$RUN_LLM" == "1" ]]; then
  python judge.py \
    --dataset "$MAY_ENRICHED" \
    --run-llm \
    --limit "$JUDGE_LIMIT" \
    --model "$MODEL" \
    --output "$JUDGE_OUTPUT"
else
  echo "RUN_LLM=0, skipping model calls."
fi

{
  echo "run_dir=$RUN_DIR"
  echo "source_file=$SOURCE_FILE"
  echo "date_range=[$START_DATE, $END_DATE_EXCLUSIVE)"
  echo "total_may_records=$TOTAL_MAY_RECORDS"
  echo "judge_limit=$JUDGE_LIMIT"
  echo "model=$MODEL"
  echo "run_llm=$RUN_LLM"
  echo "raw_dataset=$MAY_RAW"
  echo "url_processed_dataset=$MAY_URL_PROCESSED"
  echo "enriched_dataset=$MAY_ENRICHED"
  echo "preview_file=$PREVIEW_FILE"
  echo "judge_output=$JUDGE_OUTPUT"
  echo "cache_file=$CACHE_FILE"
} > "$SUMMARY_FILE"

echo "Done."
echo "Summary: $SUMMARY_FILE"
echo "Enriched dataset: $MAY_ENRICHED"
echo "Preview: $PREVIEW_FILE"
if [[ "$RUN_LLM" == "1" ]]; then
  echo "Judge output: $JUDGE_OUTPUT"
fi
