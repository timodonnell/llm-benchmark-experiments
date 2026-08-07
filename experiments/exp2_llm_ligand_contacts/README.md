---
experiment:
  id: exp2
  title: "Can a general-purpose LLM identify a ligand's contact residues from a structure file?"
  kind: evals
  status: dev-sweep-complete
---

# exp2 — LLM protein–ligand contact identification

**Question.** Given the coordinate text of a protein–ligand complex and the identity of
the bound ligand, which protein residues does the LLM say are within 4.0 Å of it?

**Answer (dev sweep, GPT-OSS 20B, 16 structures): no.** Pooled over every response that
produced a residue set at all, F1 is **0.052** [0.017, 0.096] — *below* a random pick of
the same size (0.067) and far below naming binding-enriched residue types with no
geometry at all (0.167). Its false positives sit a median **14.3 Å** from the ligand,
against a 4 Å criterion.

And that is scored on the 17% of requests that produced an answer. **53% of successful
responses were literally `{"contacts": []}`** and another 10% spent the entire 32k-token
budget reasoning and emitted nothing. Of the answers that did arrive, **44 of 52 are a
single unbroken run of consecutive residue numbers** — `frac_consecutive` = 0.98, the
same degenerate shape exp1 found, in a task where the answer was sitting in the prompt.

<img src="plots/dev_where_we_stand.png" alt="GPT-OSS 20B pooled against oracle, sticky_prior, random and file_position baselines" width="92%">

This is a dev-scale result on 16 structures and one small model; see *Dev sweep* below
for what it does and does not support. The full run is not yet done.

### The bar is 0.167, not chance

All four non-LLM predictors, over all 100 structures, through the same code path the
models will use:

| predictor | F1 | 95% CI | median d_fp | reads coordinates? |
|---|---:|---|---:|:--:|
| `oracle` | **1.000** | [1.000, 1.000] | — | yes — this is the whole task |
| `sticky_prior` | **0.167** | [0.143, 0.191] | 13.0 Å | **no** |
| `random_k` | 0.067 | [0.052, 0.084] | 13.9 Å | no |
| `file_position` | 0.040 | [0.024, 0.058] | 17.6 Å | no |

The `sticky_prior` and `random_k` intervals do not overlap, so that gap is real at
n=100 and not a sampling artefact.

`sticky_prior` ranks residues purely by how often each *type* lines a ligand site
across the PDB — TRP, HIS, TYR, PHE first; GLY, ALA last — takes the top K, and never
looks at a coordinate. It scores **2.5× chance**. So a model reporting F1 0.10 would
read as "50% better than random" while in fact doing strictly less than naming the
sticky residues and stopping. Any claim that a model read the coordinates has to clear
0.167, and the random line is the wrong reference.

`file_position` scoring *below* chance is the other useful surprise: in a PDB file the
ligand's HETATM records follow every protein chain, so the residues nearest it *in the
text* are the C-terminal tail of the last chain — usually nowhere near the site. The
text-adjacency shortcut is not available here, and that is now measured rather than
assumed.

<img src="plots/baselines.png" alt="Baseline F1 and false-positive distance on the 100-structure eval set" width="90%">

The full 9-variant sweep over all 100 structures is **878 requests, 41.7M input tokens,
~$3.23** on GPT-OSS 20B — measured by `--dry-run` against the frozen prompts, not
estimated.

## What this measures — and how it differs from exp1

exp1 asked a model to *predict* contacts from sequence, which is a prediction problem
with no answer in the prompt. **Here the answer is fully determined by the input.**
This is a geometry computation over ~1,000–4,000 atoms in long context, with tools off.
The ceiling is 1.0 and five lines of numpy reach it.

So the quantity of interest is not "can it do structural biology" but **can a model do
arithmetic over coordinates it is shown**, and the thing that has to be guarded against
is not a wrong answer but a *right-looking answer produced without doing the geometry*.
There are three ways to get one:

| shortcut | what it looks like | what rules it out |
|---|---|---|
| recall a published binding site | high F1 on famous entries | `v9_ligand_displaced`, `v6_full_pdb` |
| name residue types that line pockets in general | ~2× chance, no geometry | `sticky_prior` baseline, `v5_seqonly` |
| key off the ligand's position in the *text* | plausible-looking runs of residues | `file_position` baseline |

Per the repo's reporting rule #1, a score is not a capability claim until you have
checked what produced it, so those controls are deliverables rather than extras.

**Tool use is disabled by construction.** `run_eval.py` never passes a `tools` array and
`assert_no_tools()` raises if `tools`, `tool_choice`, `functions` or `function_call`
ever appear. This matters more than it did in exp1: a code interpreter solves this task
exactly, so tools-off *is* the experiment.

## Eval set

Source is the published **PoseBusters V2** list — `posebusters_paper_results.csv` from
[Zenodo record 8278563](https://zenodo.org/records/8278563), rows with
`dataset == "posebuster"`, giving 428 distinct `(pdb_id, ccd_id)` pairs. Those entries
are X-ray, *released* 2021 or later, and already curated so the named ligand is the
biologically relevant one rather than a buffer component or cryoprotectant. (Release,
not deposition: the 100 kept here carry HEADER deposition dates spanning 2020–2023.
Recency limits how much of a structure a model can have memorised, but does not
eliminate it — every one of these predates any current training cutoff, which is why
the `v9` displacement control exists rather than relying on novelty.) Naming the
ligand by CCD id is what makes the question well-posed: the prompt points at one
specific heteroatom group. The derived id list is committed to
`data/posebusters_v2_ids.csv` so a rebuild cannot silently drift.

**100 structures** survive, frozen in `data/eval_set.jsonl.gz` (3.5 MB):

| | min | median | max |
|---|---:|---:|---:|
| protein residues | 87 | 174 | 264 |
| heavy atoms | 765 | 1,415 | 2,063 |
| prompt tokens (PDB coordinates) | 30k | 56k | 80k |
| ligand heavy atoms | 8 | 27 | 57 |
| **contact residues (the answer)** | **4** | **12** | **24** |
| resolution (Å) | 0.84 | 1.58 | 2.00 |

1,209 contact residues in total; 85 single-chain and 15 two-chain entries; 91 entries
with one copy of the ligand and 9 with two. All 100 have a valid `v9` displacement, so
the decisive control has full coverage. Deposition years 2020–2023.

**The chance floor is F1 ≈ 0.069** — the median structure has 12 contact residues among
174, so a random pick of the right size lands ~7% of them. That, and the `sticky_prior`
line above it, are the numbers any model result has to clear.

Of the 428 candidates, 328 are dropped: **293 over the token cap**, 32 with no
PDB-format file at RCSB (mmCIF-only, and oversized anyway), 3 whose named CCD is absent
from the deposited entry.


**The token cap is the only filter that matters.** PoseBusters entries are large — the
median is 91k tokens as PDB coordinates — so the cap, not ligand curation, sets the
size of the eval set:

| cap | structures kept |
|---:|---:|
| 45k | 34 |
| 60k | 59 |
| **80k** | **100** |
| 100k | 160 |

80k is the ceiling a 128k-context model can actually use: 80k of prompt plus a 32k
reasoning budget is 112k, while 100k would not fit at all. Prompt size is recorded per
structure and reported as a stratum, so a size effect is measured rather than assumed.

Structures with several copies of the ligand are **kept**, not dropped. The prompt names
its target by chain *and* residue number, so a second copy is unambiguous — and it makes
the question strictly better, since the model must find the right instance. (Requiring
uniqueness would have cost 156 of the 428 entries for no benefit.)

## Ground truth

A protein residue is in contact iff **any of its heavy atoms lies within 4.0 Å of any
heavy atom of the named ligand instance**. Flat and unambiguous, so it is stated
verbatim in the prompt — the same move exp1 made with the ConFind criterion. Scored on
the asymmetric unit as deposited: no symmetry mates, no biological-assembly expansion,
and the prompt says so, so a model is not marked wrong for a crystallographic contact it
was never shown.

Each structure is normalised **once** (`structures.normalize`) and both the ground truth
and every prompt rendering derive from that one object:

* model 1 only;
* hydrogens and deuteriums dropped (the criterion is heavy-atom, and deposited H
  presence varies with refinement protocol, so keeping them would make difficulty
  depend on how an entry happened to be refined);
* waters dropped; ligands, ions and cofactors **kept**;
* alternate conformations resolved to the **highest-occupancy** conformer. gemmi's
  `remove_alternative_conformations()` keeps the *first*, which for a residue deposited
  as A=0.3 / B=0.7 silently scores against the minor conformer.

## Metric

Set prediction, so the headline is **F1** over residue keys, macro-averaged over
structures with a bootstrap CI resampled over structures (residue-level resampling
would treat one site's ~12 residues as 12 independent observations). Reported alongside:

* **Buffer-zone F1** — residues at 4.0–4.5 Å are excluded as neither truth, prediction
  nor error. A residue at 3.95 Å and one at 4.05 Å are the same physical situation; the
  gap between strict and buffer-zone F1 is how much of the error is threshold noise.
* **`d_fp`, the median distance of a false positive.** The sharpest number here. A
  random guess sits 20–30 Å from the ligand; a model that read the coordinates and
  merely miscalibrated the cutoff sits at 5–6 Å. F1 scores both as simply wrong.
  Computed against exact distances, not the eval set's 8 Å neighbour list, so a wild
  guess is not censored.
* **Exact-N** — when the prompt supplies the true count, precision ≡ recall ≡ F1.

## Baselines

Scored through the identical code path as the models — a baseline scored differently is
not a baseline. Measured on all 100 structures (`data/baselines_precision.csv`, no API
budget required):

| predictor | F1 | median d_fp (Å) | what it establishes |
|---|---:|---:|---|
| `oracle` | **1.000** | — | ceiling; validates the scorer |
| `sticky_prior` | **0.167** | 13.0 | **the line that matters** — K most binding-enriched residue *types*, no geometry |
| `random_k` | 0.067 | 13.9 | chance |
| `file_position` | 0.040 | 17.6 | text-adjacency — residues nearest the ligand in the *file* |

**`sticky_prior` is 2.5× chance while reading no coordinates at all.** That, not the
random line, is the bar: a model at 0.10 would look "50% better than random" and in fact
be doing strictly less than naming TRP/TYR/HIS and stopping.

`file_position` scoring *below* random is itself informative — in a PDB file the ligand's
HETATM records follow every protein chain, so "the residues nearest the ligand in the
text" are the C-terminal tail of the last chain, which is usually nowhere near the
binding site. The text-adjacency shortcut does not work here, and now that is measured
rather than assumed.

## Prompt variants

Held constant: the JSON response shape, the ligand named as `(chain, resseq, CCD)`,
author residue numbering, and one single-turn request per structure.

| variant | payload | criterion | N given | note |
|---|---|:--:|:--:|---|
| `v1_minimal` | headerless PDB | — | — | floor |
| `v2_criterion` | headerless PDB | ✅ | — | |
| **`v3_criterion_exactN`** | headerless PDB | ✅ | ✅ | **headline candidate** |
| `v4_criterion_strategy` | headerless PDB | ✅ | ✅ | suggests the procedure |
| `v5_seqonly` | residue list, **no coordinates** | ✅ | ✅ | control arm |
| `v6_full_pdb` | full file incl. HEADER/TITLE | ✅ | ✅ | measures the recall shortcut |
| `v7_mmcif` | headerless mmCIF | ✅ | ✅ | format sensitivity |
| `v8_lean_table` | lean coordinate table | ✅ | ✅ | parsing vs geometry |
| `v9_ligand_displaced` | headerless PDB, ligand moved | ✅ | ✅ | **decisive control** |

Measured payload cost on a 223-residue entry: lean 31k, PDB 65k, full PDB 75k, mmCIF
85k tokens. mmCIF is ~1.6× PDB for identical content, which is why PDB is the headline
payload and why `v7` is skipped on structures where its re-encoding would not fit the
context. Coverage over the 100-structure set, printed by `run_eval.py` and carried in
every table: **`v7_mmcif` 79/100, `v6_full_pdb` 99/100, everything else 100/100.**
A `v7`-vs-`v3` format comparison must therefore be read on the shared 79.

`v5_seqonly` deliberately shows a **residue list**, not a bare FASTA sequence: the
answer must be in author numbering, which has gaps and insertion codes and cannot be
recovered from a sequence string. A model handed only letters could not name a residue
even if it knew which one it meant, and the arm would measure that impossibility rather
than the absence of geometry.

**`v9_ligand_displaced` is read two ways.** The ligand is rigidly translated ≥ 15 Å to a
clash-free site that still contacts the protein, and the responses are scored against
*both* the displaced ground truth and the original deposited one. A model computing
geometry hits the displaced set; a model recalling the entry's published site hits the
original. Comparing `v9`'s F1 to `v3`'s would confound recall with difficulty — a
translated ligand sits in a shallow surface site while the deposited one sits in a
buried pocket, and no amount of search makes those equally hard — but the two-way
reading is internal to one set of responses, so difficulty cancels.

**Handing over N is a strictly easier setting** than a blind one, and is labelled as
such wherever it appears.

## Dev sweep

GPT-OSS 20B, all 9 variants, the 16-structure size-stratified dev subset, greedy,
`reasoning_effort=low`. 140 requests, 22 min, **$0.36**.

### Most requests produce no answer

| outcome | n | share |
|---|---:|---:|
| usable residue set | **24** | 17% |
| `{"contacts": []}` — a well-formed refusal | **67** | 48% |
| other unparseable / no residue survived filtering | 35 | 25% |
| `ReasoningBudgetExhausted` (32k spent, nothing emitted) | 14 | 10% |

The empty list is not a parsing failure: the model returns valid JSON containing zero
residues. Every variant does it, including the ones that state the criterion, supply
the true count, and suggest a procedure.

### What the answers look like

| variant | n | `frac_consecutive` | `frac_sticky` | (background) | n_pred |
|---|---:|---:|---:|---:|---:|
| `v1_minimal` | 2 | 1.000 | 0.382 | 0.385 | 16.0 |
| `v2_criterion` | 1 | 1.000 | 0.384 | 0.364 | 99.0 |
| `v3_criterion_exactN` | 6 | 0.983 | 0.288 | 0.332 | 10.8 |
| `v4_criterion_strategy` | 3 | 1.000 | 0.378 | 0.351 | 9.3 |
| `v5_seqonly` | 1 | 1.000 | 0.400 | 0.308 | 10.0 |
| `v6_full_pdb` | 4 | 0.978 | 0.345 | 0.375 | 12.5 |
| `v7_mmcif` | 2 | 1.000 | 0.390 | 0.342 | 11.5 |
| `v8_lean_table` | 2 | 1.000 | 0.367 | 0.351 | 9.5 |
| `v9_ligand_displaced` | 3 | 0.875 | 0.444 | 0.343 | 5.0 |

`frac_consecutive` at 0.98 means essentially every adjacent pair of predicted residue
numbers differs by exactly 1. **44 of 52 answers are one unbroken run** — the model
picks a starting residue and counts upward. `frac_sticky` tracks its background almost
exactly, so it is not even using the residue-type prior that `sticky_prior` shows to be
worth 2.5× chance; it is emitting a contiguous block.

That is exp1's arithmetic sweep in a new setting. exp1 could at least argue the model
had nothing to go on. Here the coordinates are in the prompt.

**`v4_criterion_strategy` is the sharpest evidence.** It spells out the procedure —
find the ligand atoms, compute per-residue distances, keep those under the cutoff — and
still produces a contiguous run (`frac_consecutive` 1.000) scoring 0.067. Being told
how does not help.

### The displacement control is uninformative here

`v9` scores **0.000 against the displaced ground truth and 0.000 against the original**
(n=3). The control is built to separate computing from recalling, and the answer is
neither: a contiguous block matches no binding site, real or displaced. The control
will only start earning its keep once a model scores above the floor at all.

### Reasoning effort is a capability cliff, not a setting

| `reasoning_effort` | outcome on the smallest dev structure (31k tokens) |
|---|---|
| `low` | answers in **3.6 s**, 239 output tokens |
| `medium` | 16k budget spent reasoning, **no answer** |
| Together default | 32k budget spent reasoning, **no answer** |

At medium and above the model tries to walk the coordinates atom by atom and never
converges. The sweep therefore runs at `low`, which means the headline describes a model
answering quickly rather than one trying hard — stated here because it is a real
limitation of what was measured, not a footnote. A larger budget does not fix it: 14 of
140 requests hit the 32k ceiling even at `low`, one after 150,417 characters of
reasoning.

### What this does and does not support

**Supported:** GPT-OSS 20B does not do this task. It refuses more often than it answers,
and its answers are a contiguous block of residue numbers that scores at or below chance
with false positives 14 Å from the ligand.

**Not supported:** any ranking among the nine variants. Per-variant `n` is 1–6 after the
refusals, so the differences in that table are noise — `v2_criterion` shows F1 0.200 off
a *single* response that emitted 99 residues for an 11-contact structure. The pooled
number is the only F1 here that should be quoted, and exp2's own reproducibility floor
(`repeat_variance.py`) has not been measured yet, so even it has an unquantified
resolution limit.

## The pre-spend gate

`test_harness.py` must exit 0 before any budget is spent. exp1's gate compared against
MarinFold's published per-protein numbers; there is no equivalent published table for
this task, so this one asserts the two things that would otherwise silently invalidate
every score.

**1. The ground truth is right.** Three independent implementations must agree on every
structure: the committed naive numpy all-pairs, gemmi's spatial index, and a
from-scratch parser that reads the *deposited* file by column slicing and uses no gemmi
at all. The third is the one that matters — the first two share `normalize()`, so a
misuse of gemmi's altloc, model or element handling would agree with itself and be
invisible. Those are exactly the bugs that produce plausible, wrong numbers.

**2. The model is shown a file that contains the answer.** Every ground-truth residue
must appear in the rendered payload, the named ligand's atom count in the payload must
match the record, the rendered text must re-parse to the atoms it was rendered from,
each exact-N prompt must state the count it is scored against, and no ground-truth
residue list may appear in the instruction text.

Plus the parser's 13 rejection paths and the metric's degenerate cases (oracle → 1.0,
empty → 0.0 rather than NaN, predict-everything → recall 1.0 and precision = base rate,
furthest-residue → uncensored large `d_fp`).

**BioLiP2 is not checked.** The plan called for cross-checking against its published
binding-residue lists; its download endpoint answers HTTP 200 with a zero-byte body from
this workstation, so the check would be permanently skipped and is not implemented. The
from-scratch parser covers the definitional-drift class it was meant to catch. This is
stated rather than left as an unexplained absence.

## Harness bugs found (and what they would have cost)

All three surfaced in the *first* dev sweep, which is the reason it was thrown away and
re-run. Recorded because each produced plausible-looking data that was wrong.

1. **Reasoning was never captured.** Together streams gpt-oss's chain of thought in a
   delta field called `reasoning`; the harness, inherited from exp1, read only
   `reasoning_content`. Every response therefore recorded *0 chars of reasoning*, making
   a request that spent its whole 32k budget thinking indistinguishable from one that
   returned nothing — a capability limit disguised as an empty reply. `usage`
   `reasoning_tokens` is also 0 for gpt-oss on Together even when the entire completion
   was reasoning, so `completion_tokens` is the only trustworthy count. With the fix the
   same failures report up to 150,417 characters.

2. **The response-format example was copyable, and was copied.** It illustrated the
   answer shape as `{"chain": "A", "resseq": 145, "resname": "TYR"}`, and **15% of
   non-empty responses came back containing A:145 TYR — always as the first entry, and
   in 0 of 11 cases was residue 145 actually a TYR in the structure being asked about.**
   Several then counted upward from it. A format example built from plausible values is
   an answer the prompt hands over for free; it is now angle-bracket placeholders.
   `test_harness.py` gained a check that rejects any concrete residue value in the
   instruction text, plus a regression assertion that the check fires on the exact
   string that caused this. The contaminated run is kept at
   `data/archive/responses_dev_format_example_copied.jsonl.gz` as the evidence.

   Note what this would have cost: the copied residues form contiguous runs, so the
   degeneracy diagnostic would have read ~1.0 either way. The prompt-induced artefact
   and the model's own artefact look identical in the summary statistics, and only
   reading the raw responses separated them.

3. **The resume key did not include the prompt.** Fixing (2) and re-running would have
   skipped every structure as already done, silently scoring the contaminated responses
   a second time. The key now carries a SHA-256 prefix of the exact prompt sent — the
   same lesson temperature taught exp1.

## Reproducibility

exp1 established that Together's serving is **not reproducible at `temperature=0`** —
0/16 proteins scored identically across three greedy repeats, and the resulting spread
was larger than the entire gap between the model and chance. `repeat_variance.py`
measures this experiment's own floor before any difference is reported as an effect.

Everything else is pinned: the eval set is frozen and committed, baseline seeds derive
from a SHA-256 of the PDB id rather than Python's per-process `hash()`, and the
displacement search is deterministic given its seed.

## Running

```bash
. ~/.config/llm-benchmark/env          # TOGETHER_API_KEY, kept outside the repo
cd experiments/exp2_llm_ligand_contacts
uv venv --python 3.11 && uv pip install openai gemmi tiktoken numpy pandas matplotlib

python build_eval_set.py --out data/eval_set.jsonl.gz   # fetches RCSB + Zenodo
python test_harness.py                                  # must pass before spending
python run_eval.py --out /dev/null --dry-run            # measured tokens and cost

# dev sweep: all 9 variants on a size-stratified 16-structure subset
python run_eval.py --model openai/gpt-oss-20b --out data/responses_dev.jsonl \
    --subset dev --temperature 0.0 --concurrency 8
python score.py --responses data/responses_dev.jsonl --out-prefix data/dev --baselines
python summarize.py --precision-csv data/dev_precision.csv \
    --diagnostics-csv data/dev_diagnostics.csv --out data/dev_summary.md
```

Any OpenAI-compatible endpoint works:

```bash
python run_eval.py --provider openrouter --model <id> --out data/responses_or.jsonl
python run_eval.py --base-url https://my-endpoint/v1 --api-key-env MY_KEY --model <id> \
    --out data/responses_custom.jsonl
```

`run_eval.py` is resumable — it skips any (model, effort, temperature, variant,
structure) already written, so an interrupted run continues where it stopped.

## Artifacts

| file | what |
|---|---|
| `data/posebusters_v2_ids.csv` | the frozen 428-entry source list |
| `data/eval_set.jsonl.gz` | the eval set: prompt-ready coordinates, ligand spec, ground truth with distances, displacement, strata |
| `data/responses_*.jsonl.gz` | raw model responses, usage, latency — one line per request |
| `data/*_precision.csv` | tidy metrics, one row per (predictor, structure, variant, scored-against) |
| `data/*_diagnostics.csv` | parse method, rejection counts, degeneracy, tokens |
| `data/*_summary.md` | headline tables, the coordinate-reading section, degeneracy, coverage |
| `plots/` | the headline figure |
