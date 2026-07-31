---
experiment:
  id: exp1
  title: "Can a general-purpose LLM predict residue-residue contacts from sequence?"
  kind: evals
  status: complete
---

# exp1 — LLM residue–residue contact prediction

**Question.** Given only a protein's amino-acid sequence and no tools, how well can a
general-purpose LLM rank residue pairs by whether they are in contact in the folded
structure?

**Answer: not at all.** GPT-OSS 20B scores **0.027** R-precision over all 554 proteins,
against **0.012** for a random ranking and **0.755** for ESMFold on the identical set.
That places it level with MarinFold's own *untuned* 1.5B checkpoint (0.029) — the one
MarinFold characterised as near-chance before tuning — while the tuned version of that
same small model reaches 0.339 and its best inference recipe 0.535. Worse, the 2.2×
lift over chance is not prediction at all: 98% of the model's output is an arithmetic
sweep (`(1,7), (2,8), (3,9), …`), and on short-range contacts it scores *below* random.

<img src="plots/where_we_stand_rprecision.png" alt="Contact R-precision: GPT-OSS 20B and Qwen3.5 9B vs MarinFold contacts-v1, Protenix-v2, ESMFold, ESMFold2 (n=554)" width="85%">

The framing follows [ProteinGym-LLM](https://www.proteingymllm.com/): a single-turn
prompt, no tools, no alignments, no structures, a ranked list as the answer, and a
rank-based metric. The eval set, ground truth and metric are lifted unchanged from
[MarinFold](https://github.com/Open-Athena/MarinFold), so these numbers sit directly
next to the predictors that project already measured.

## Results

Mean R-precision (bootstrap 95% CI over proteins). Baselines are MarinFold's committed
per-protein rows, re-aggregated here through the same code path.

| family | predictor | n | R-prec (all) | 95% CI | long |
|---|---|---:|---:|---|---:|
| structure | Protenix-v2 · MSA | 554 | 0.812 | — | 0.795 |
| structure | ESMFold2 | 554 | 0.786 | — | 0.769 |
| structure | ESMFold | 554 | 0.755 | — | 0.732 |
| structure | Protenix-v2 · single-seq | 554 | 0.603 | — | 0.572 |
| specialist LM | MarinFold #117 best (n=100 rollouts) | 554 | 0.535 | — | 0.485 |
| specialist LM | MarinFold-cv1 (K=10 ens.) | 554 | 0.376 | — | 0.315 |
| specialist LM | MarinFold #61 | 554 | 0.339 | — | 0.270 |
| general LLM | Qwen3.5 9B | **22** | 0.034 | [0.015, 0.055] | 0.032 |
| general LLM | GPT-OSS 20B + strategy | **278** | 0.030 | [0.025, 0.036] | 0.018 |
| specialist LM | MarinFold #67 (**untuned**) | 554 | 0.029 | — | 0.022 |
| **general LLM** | **GPT-OSS 20B** | **554** | **0.027** | **[0.024, 0.029]** | **0.015** |
| chance | random ranking | 554 | 0.012 | [0.011, 0.013] | 0.011 |

Only **GPT-OSS 20B / `v7_confind_exactR`** has full coverage. The other two LLM cells
were cut short by a Together credit limit and cover a subset; their means are reported
with `n` and should not be read as full-set results. Qwen at n=22 in particular is not
a measurement — see *Qwen3.5 9B could not complete the task* below.

### The above-chance score is not a prediction

| variant | `frac_consecutive` | `frac_top_sep` | pairs emitted (med, usable) |
|---|---:|---:|---:|
| GPT-OSS 20B `v7_confind_exactR` | **0.98** | 0.77 | 138 |
| GPT-OSS 20B `v7_..._strategy` | **0.94** | 0.66 | 157 |

`frac_consecutive = 0.98` means 98% of adjacent list entries step by exactly (+1, +1).
Asked for exactly R pairs, the model fills the quota by walking a fixed separation:

```
T1122-D1:  (1,7), (2,8), (3,9), (4,10), ...     fixed +6 offset (the minimum allowed)
T1125-D4:  (1,21), (2,22), (3,23), ...          fixed +20 offset
T1038-D2:  (1,7), (1,8), (1,9), (1,10), ...     fan from residue 1
```

A sweep beats a uniform random ranking because real contacts are not uniform over
separations — any systematic short-separation bias picks up hits. The **short-range
column is the tell**: GPT-OSS scores **0.021 vs random 0.024**, i.e. *worse than
chance* where its offsets do not align with contact density. A shift probe (translating
every prediction by ±1, ±2) does not change the hit count, ruling out an off-by-one
indexing bug.

**This is partly induced by the prompt.** The `v6_strategy_nopattern` variant explicitly
bans arithmetic pair-generation, and the sweep does stop (`frac_consecutive` 0.99 →
0.005) — but the model then emits ~46 pairs instead of ~254 and the score does not
improve. So the degeneracy is not concealing competence; it is what the model falls
back on when it has nothing to say.

### Qwen3.5 9B could not complete the task

| outcome | n |
|---|---:|
| usable response | 22 |
| `ReasoningBudgetExhausted` (32k tokens spent, no answer) | 56 |
| `RemoteProtocolError` | 24 |
| `APIStatusError` (HTTP 402, credit limit) | 1006 |

On the 22 responses it did produce, Qwen was **not** degenerate
(`frac_consecutive` = 0.00, 135 pairs against a 124 budget) — it attempts real
predictions and is simply unable to finish most of them. It consumes the full 32k-token
budget on reasoning and emits nothing — 56 confirmed
cases, one taking 476 s to produce zero output, at a median 14.2k output tokens per
attempt versus GPT-OSS's 5.4k. The budget was deliberately held equal across models;
raising it for Qwen alone would have made the comparison meaningless. The 402s are a
billing artefact, not a model property, and affected both models.

## Eval set

554 monomeric protein chains — the fixed benchmark from MarinFold
[#89](https://github.com/Open-Athena/MarinFold/issues/89):

| dataset | n | what it is |
|---|---:|---|
| `denovo_pdb` | 396 | the exp65 low-MSA-depth / novel-fold set |
| `foldbench100` | 100 | FoldBench-100 monomers |
| `cameo_hard` | 32 | hard CAMEO targets |
| `casp_fm` | 26 | CASP free-modelling targets |

Length: min 30, median 161, max 761 residues. 91,525 ground-truth contacts (median 138
per protein, 0.84 per residue).

## Ground truth

Side-chain **contact degree** from [pyconfind](https://github.com/timodonnell/pyconfind)
on the *experimental* structure with `native_only=True` and confind defaults
(`contact_distance=3.0`, `dcut=25.0`, `clash_distance=2.0`). A pair `(i, j)` is a
contact iff degree `>= 0.001` **and** separation `j - i >= 6`.

This is exactly the `contacts-v1` definition MarinFold trains on and the criterion used
to score Protenix-v2, ESMFold and ESMFold2 — which is what makes the baselines
comparable. `test_harness.py` asserts this repo reproduces exp78's published
`n_true_contacts` and `n_candidate` for **all 554 proteins × 4 ranges**; a drift there
would silently invalidate every comparison, so it is a hard failure rather than a
warning. 19/19 checks pass.

## Metric

**R-precision**: rank all candidate pairs, take the top R where R is the protein's true
contact count in that range, report precision over that prefix. At k = R precision
equals recall, so the ceiling is 1.0 for every protein regardless of contact density.
Also computed: precision @ {L, L/2, L/5}, ranking AUC, and `own` (precision over just
the pairs the model emitted).

* **Candidate universe** — upper-triangular pairs over residues *resolved in the
  ground-truth structure*, identical for every predictor.
* **Ranges** — `all` (sep ≥ 6), `short` [6,11], `medium` [12,23], `long` [≥ 24].
* **Ranked list → score matrix** — rank r of n gets score `n − r`; unpredicted pairs
  score 0 and tie-break in `(i, j)` order, the same treatment MarinFold's LM scoring
  gives its own zero-probability pairs.

`metrics.py` is a direct port of MarinFold exp89's `compute_metrics.py`.

## Prompting

Nine variants in `prompts.py`, all asking for a JSON list `{"contacts": [[i, j], ...]}`
with 1-based residue numbers. The headline uses **`v7_confind_exactR`**: the ConFind
criterion stated verbatim plus a demand for exactly R pairs.

| variant | ConFind def | budget | strategy | note |
|---|:--:|:--:|:--:|---|
| `v1_minimal` | — | — | — | floor |
| `v2_confind` | ✅ | — | — | |
| `v2_confind_plainseq` | ✅ | — | — | bare sequence string (ablation) |
| `v3_confind_budget` | ✅ | ~1.5L | — | |
| `v4_confind_budget_strategy` | ✅ | ~1.5L | ✅ | |
| `v5_strategy_nodefinition` | — | ~1.5L | ✅ | |
| `v6_strategy_nopattern` | ✅ | ~1.5L | ✅ | bans arithmetic generation |
| **`v7_confind_exactR`** | ✅ | **exactly R** | — | **headline** |
| `v7_confind_exactR_strategy` | ✅ | exactly R | ✅ | |

Held constant: 1-based numbering, the JSON response shape, and the sequence rendered as
numbered 60-aa lines in groups of 10 (except in the `plainseq` ablation, which scored
slightly worse — 0.029 vs 0.043 own-precision on dev).

**`v7` hands the model the true contact count.** That is a strictly easier setting than
the structure predictors got: they rank every pair and are truncated at R post-hoc,
using no information they had. The 0.027 is therefore an upper bound relative to a
blind setting. It also collapses the calibration problem — at exactly R predictions,
R-precision ≡ precision ≡ recall.

**Tool use is disabled by construction.** `run_eval.py` never passes a `tools` array and
`assert_no_tools()` raises if `tools`, `tool_choice`, `functions` or `function_call`
ever appear in the request. The model cannot run ConFind, fold the structure, or search.

<img src="plots/prompt_sweep.png" alt="Prompt-variant sweep on the 16-protein dev subset" width="70%">

## Reproducibility floor

**Together's serving is non-deterministic even at `temperature=0`.** Three greedy calls
with an identical prompt returned 452 chars, 449 chars, and one empty response — batched
MoE inference reorders reductions. Three full greedy repeats of the 16-protein dev
subset:

| | value |
|---|---:|
| mean R-precision per run | 0.0375, 0.0239, 0.0270 |
| aggregate spread | **0.0135** |
| mean per-protein SD | 0.0205 |
| proteins scoring identically across runs | **0/16** |

The spread at n=16 (0.0135) is larger than the entire gap between GPT-OSS and random.
At n=554 it shrinks ~5.9× to roughly 0.002. **Differences below ~0.002 between cells in
this benchmark are not resolvable**, and the dev-sweep variant ranking should not be
read as a ranking — a variant looked non-degenerate on dev and degenerate at scale
purely from sampling.

## Harness bugs found (and what they would have cost)

Recorded because each produced plausible-looking numbers that were wrong:

1. **Silent empty responses.** Together signals some failures inside an otherwise-200
   stream: final chunk `finish_reason="error"`, no content, no usage, no SDK exception.
   These recorded as *successful empty responses* and would have deflated Qwen's score
   by ~60%. Now raised as `TransientUpstreamError` and retried.
2. **Retrying a deterministic failure.** `finish_reason="length"` with empty content
   means the model spent its whole budget reasoning — deterministic in
   (model, prompt, max_tokens). It was being retried 4×, burning ~160k tokens and ~20
   minutes per protein to fail identically. Now `ReasoningBudgetExhausted`, never
   retried, reported as its own outcome.
3. **Unset temperature.** The first full run sampled at Together's nonzero default; the
   same prompt on the same protein flipped between predicting and sweeping across runs
   (5/15 proteins). Fixed to greedy; temperature is now in the resume key so different
   decodes cannot merge. The sampled run is kept at
   `data/archive/responses_full_sampled_nondeterministic.jsonl.gz` as the evidence.

## Running

```bash
. ~/.config/llm-benchmark/env          # TOGETHER_API_KEY, kept outside the repo
cd experiments/exp1_llm_contact_prediction
uv venv --python 3.11 && uv pip install openai numpy pandas scikit-learn matplotlib seaborn

python build_eval_set.py --out data/eval_set.jsonl.gz   # needs the MarinFold checkouts
python test_harness.py                                  # must pass before spending budget

# prompt sweep on a length-stratified 16-protein dev subset
python run_eval.py --model openai/gpt-oss-20b --out data/responses_dev.jsonl \
    --subset dev --temperature 0.0 --concurrency 12
python score.py --responses data/responses_dev.jsonl --out-prefix data/dev --random-baseline

# full run
python run_eval.py --model openai/gpt-oss-20b --out data/responses_full.jsonl \
    --variant v7_confind_exactR --temperature 0.0 --concurrency 16
python score.py --responses data/responses_full.jsonl --out-prefix data/full --random-baseline
python summarize.py --precision-csv data/full_precision.csv \
    --diagnostics-csv data/full_diagnostics.csv --out data/full_summary.md
python plot.py --precision-csv data/full_precision.csv --sweep-csv data/dev_precision.csv \
    --out plots/where_we_stand_rprecision.png

# reproducibility floor
python repeat_variance.py --model openai/gpt-oss-20b --variant v7_confind_exactR \
    --repeats 3 --out data/repeat_variance_gptoss.json
```

`run_eval.py` is resumable — it skips any (model, temperature, variant, protein) already
written, so an interrupted run continues where it stopped.

## Models

| model | Together id | $/Mtok in / out | note |
|---|---|---|---|
| GPT-OSS 20B | `openai/gpt-oss-20b` | 0.05 / 0.20 | full coverage |
| Qwen 3.5 9B | `Qwen/Qwen3.5-9B` | 0.17 / 0.25 | see FP8 note |
| Kimi K3 | `moonshotai/Kimi-K3` | 3.00 / 15.00 | evaluated, then dropped on cost |

`Qwen3.5-9B-FP8` is in Together's catalogue but is **not served on the serverless API**
(dedicated endpoints only — `Unable to access non-serverless model`), so the unquantised
`Qwen/Qwen3.5-9B` build stands in. Kimi K3 runs at maximum thinking effort with no
working effort knob; it spent 9+ minutes and most of a 32k budget on a single protein,
putting a full run at ~$270 and ~9 hours, so it was dropped in favour of the small
models. Total spend for the results here: **under $10**.

## Artifacts

| file | what |
|---|---|
| `data/eval_set.jsonl.gz` | the frozen 554-protein set: sequence, resolved residues, all contacts, strata |
| `data/responses_*.jsonl.gz` | raw model responses, usage, latency — one line per request |
| `data/*_precision.csv` | tidy metrics, one row per (model, protein, range, cut) |
| `data/*_diagnostics.csv` | per-response parse method, pairs emitted, degeneracy, tokens |
| `data/full_summary.md` | headline tables with CIs, strata, degeneracy verdicts |
| `data/repeat_variance_gptoss.json` | the reproducibility floor |
| `plots/` | the headline figure and the prompt sweep |
