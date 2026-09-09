# llm-benchmark-experiments

Benchmarks of general-purpose LLMs on specialist computational-biology tasks —
structure prediction, sequencing-data interpretation.

Each experiment asks a narrow, falsifiable question — *can a frontier LLM, given only
the raw evidence and no tools, do the thing a specialist model or a trained human is
relied on to do?* — and answers it against a fixed eval set with an established metric,
so the result lands next to published numbers instead of in a vacuum.

Where possible the eval set, ground truth and metric are lifted unchanged from an
existing project ([MarinFold](https://github.com/Open-Athena/MarinFold) for the contact
work, the [AML31](https://aml31.genome.wustl.edu/) platinum/gold lists for variant
review) rather than re-derived. That is deliberate: the interesting comparison is against
specialist predictors and published human performance, and re-implementing a metric is
the easiest way to accidentally produce a number that cannot be compared to anything.

## Current results

### exp1 — residue–residue contact prediction

Prompt with an amino-acid sequence, ask for a confidence-ranked list of residue pairs in
contact. No tools, no alignments, no structures.

<img src="experiments/exp1_llm_contact_prediction/plots/where_we_stand_rprecision.png" alt="Contact R-precision: GPT-OSS 20B and Qwen3.5 9B vs MarinFold contacts-v1, Protenix-v2, ESMFold and ESMFold2 on the 554-protein eval set" width="85%">

**General-purpose LLMs cannot do this task.** GPT-OSS 20B scores **0.027** R-precision
over all 554 proteins, against **0.012** for a random ranking and **0.755** for ESMFold
on the identical set. That is level with MarinFold's own *untuned* 1.5B checkpoint
(0.029) — the one MarinFold characterised as near-chance before tuning — while the tuned
version of that same small model reaches 0.339 and its best inference recipe 0.535.

The small lift over chance is not prediction. 98% of the model's output is an arithmetic
sweep — `(1,7), (2,8), (3,9), …` at a fixed separation — which beats a uniform random
ranking only because real contacts are not uniformly distributed over separations. On
short-range contacts, where those offsets stop aligning with contact density, the model
scores *below* random.

Full write-up, methodology and caveats: [`experiments/exp1_llm_contact_prediction`](experiments/exp1_llm_contact_prediction/README.md).

### exp2 — somatic variant review

Show the model the read-count evidence a human analyst inspects when deciding whether a
candidate somatic mutation is real — tumor and matched normal, per-allele base and
mapping quality, strand split, position within read, local reference context — and ask
whether independent ~1,500× orthogonal sequencing confirms it. Human reviewers were
measured on this exact task by [Barnell et al. 2019](https://www.nature.com/articles/s41436-018-0278-z):
77.4% before reading their manual-review SOP, 94.1% after.

<img src="experiments/exp2_somatic_variant_calling_filtering/plots/benchmark_accuracy.png" alt="Benchmark accuracy on the random balanced set and the matched-hard set, for heuristics, classical ML, DeepSVR and LLMs" width="95%">

**The apparent competence is a coverage shortcut.** On a randomly sampled balanced set
gpt-oss-120b scores **94.8%**, level with post-SOP human reviewers — but it agrees with
the one-line rule `tumor VAF ≥ 0.20` on 91.7% of those examples. Match each validated
variant to a non-validated one on depth, ALT count and VAF, and accuracy falls to
**57.8%** against a 50% floor, below gradient boosting (AUROC 0.756) and below the 2018
DeepSVR classifier (0.791) on the same examples. It keeps following the VAF cue after
matching has made it useless: on the examples where the rule is wrong it is right 19.9%
of the time. The SOP text that lifted humans by 16.7 points moves it by −0.6.

Building the benchmark meant recovering the AML31 read-count tables from deleted-but-
reachable blobs in DeepSVR's git history and breaking the obfuscation on their row ids.
The exact Barnell 300 could not be recovered and is not claimed:
[`provenance/RECONSTRUCTION.md`](experiments/exp2_somatic_variant_calling_filtering/provenance/RECONSTRUCTION.md)
records what survived, what did not, and what that costs the comparison.

Full write-up: [`experiments/exp2_somatic_variant_calling_filtering`](experiments/exp2_somatic_variant_calling_filtering/README.md),
with the detailed account in [`WRITEUP.md`](experiments/exp2_somatic_variant_calling_filtering/WRITEUP.md).

## Experiments

| experiment | task | eval set | models | status |
|---|---|---|---|---|
| [exp1](experiments/exp1_llm_contact_prediction/README.md) | residue–residue contact prediction | MarinFold 554-protein set (FoldBench-100 + CASP-FM + CAMEO-hard + low-MSA de-novo) | GPT-OSS 20B, Qwen3.5 9B, Kimi K3 | complete |
| [exp2](experiments/exp2_somatic_variant_calling_filtering/README.md) | somatic variant review: predicting orthogonal validation | AML31 (Griffith et al. 2015) — 1,251 candidates, platinum/gold labels from ~1,500× capture | GPT-OSS 120B/20B, GLM-5.3 | complete |

## Conventions

Each experiment is a self-contained directory under `experiments/` with:

* a `README.md` opening with the question and the answer, then methodology and caveats;
* a frozen, committed eval set, so a re-run scores the same examples;
* a harness check that reproduces a published number from the source project **before**
  any API budget is spent — `test_harness.py` in exp1, `scripts/08_validate_deepsvr_baseline.py`
  in exp2 (which reruns the published DeepSVR classifier over the rebuilt feature table
  and must land near its reported AUROC). If the ground-truth criterion or candidate
  universe drifts, every comparison in the experiment is silently wrong, so that is a
  hard failure rather than a warning;
* raw model responses committed (gzipped) alongside the derived tables, so scores can be
  recomputed under a different metric without re-running anything;
* its own `pyproject.toml` and virtualenv.

### Reporting

Three rules the experiments follow, each because breaking it produced a plausible but
wrong number at some point during exp1:

1. **A score is not a capability claim until you have checked what produced it.** A model
   can fill a requested output budget with a mechanical pattern that is well-formatted,
   exactly the right length, and worth nothing. exp1 reports a degeneracy diagnostic next
   to every score for this reason.
2. **Coverage is stated, never implied.** A mean over 22 proteins and a mean over 554 are
   different claims and are labelled as such in tables and figures alike.
3. **Provider non-determinism is measured, not assumed away.** `temperature=0` does not
   make Together's serving reproducible — 0/16 proteins scored identically across three
   greedy repeats — so each experiment quantifies its own resolution floor and does not
   report differences below it.

### Credentials

API keys live outside the repo (`~/.config/llm-benchmark/env` on the workstation, sourced
from `~/.bashrc`) and are read from the environment. Nothing key-shaped is ever committed.
