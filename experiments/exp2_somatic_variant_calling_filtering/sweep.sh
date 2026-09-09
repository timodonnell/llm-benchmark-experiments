#!/usr/bin/env bash
# The full evaluation sweep, in the order it was run.
#
# Resumable: every run appends to a JSONL keyed by (model, variant, example_id,
# repeat), and re-running skips tuples already on disk.  Costs below are the actual
# Together spend, printed by cost.py.
#
# Frontier models are restricted to the two decisive sets (`barnell_derived_300` for
# the easy contrast, `matched_hard` for the headline) because GLM-5.3 emits ~2.8k
# output tokens per call; running it over everything would have cost more than the
# whole rest of the sweep combined.  DeepSeek-V4-Pro was dropped for the same reason.
set -u
cd "$(dirname "$0")"
. ~/.config/llm-benchmark/env
PY=.venv/bin/python
OUT=data/results/responses_full.jsonl
CONC=${CONC:-12}

# --- open-weight models, all sets ------------------------------------------------
for spec in \
  "openai/gpt-oss-120b v2_sop" \
  "openai/gpt-oss-120b v1_bare" \
  "openai/gpt-oss-20b  v2_sop" ; do
  set -- $spec
  for s in main matched_hard; do
    echo "=== $1 / $2 / $s ==="
    $PY run_eval.py --model "$1" --variant "$2" --set "$s" --out "$OUT" --concurrency "$CONC"
  done
done

# --- frontier model, decisive sets only ------------------------------------------
# 24k max tokens: at 8k, 11% of GLM-5.3's calls hit the cap while still reasoning.
for s in barnell_derived_300 matched_hard; do
  echo "=== zai-org/GLM-5.3 / v2_sop / $s ==="
  $PY run_eval.py --model zai-org/GLM-5.3 --variant v2_sop --set "$s" \
      --out "$OUT" --max-tokens 24000 --concurrency "$CONC"
done

# --- run-to-run variance ----------------------------------------------------------
echo "=== 3 sampled repeats, matched_hard ==="
$PY run_eval.py --model openai/gpt-oss-120b --variant v2_sop --set matched_hard \
    --out data/results/responses_repeats.jsonl --repeats 3 --temperature 0.7 --concurrency "$CONC"

# --- secondary mechanistic task (artifact tags) -----------------------------------
echo "=== artifact tags, matched_hard ==="
$PY run_eval.py --model openai/gpt-oss-120b --variant v3_tags --set matched_hard \
    --out data/results/responses_tags.jsonl --concurrency "$CONC"

echo "SWEEP DONE"
