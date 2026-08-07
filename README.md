# llm-benchmark-experiments

Benchmarks of general-purpose LLMs on structural-biology prediction tasks.

Each experiment asks a narrow, falsifiable question — *can a frontier LLM, prompted
with a sequence and given no tools, do the thing a specialist model is trained to do?*
— and answers it against a fixed eval set with an established metric, so the result
lands next to published numbers instead of in a vacuum.

Where possible the eval set, ground truth and metric are lifted unchanged from an
existing project ([MarinFold](https://github.com/Open-Athena/MarinFold) for the contact
work) rather than re-derived. That is deliberate: the interesting comparison is against
specialist predictors, and re-implementing a metric is the easiest way to accidentally
produce a number that cannot be compared to anything.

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

## Experiments

| experiment | task | eval set | models | status |
|---|---|---|---|---|
| [exp1](experiments/exp1_llm_contact_prediction/README.md) | residue–residue contact prediction | MarinFold 554-protein set (FoldBench-100 + CASP-FM + CAMEO-hard + low-MSA de-novo) | GPT-OSS 20B, Qwen3.5 9B, Kimi K3 | complete |
| [exp2](experiments/exp2_llm_ligand_contacts/README.md) | protein–ligand contact identification *from the structure file* | PoseBusters V2, 100 structures under a 128k context budget | GPT-OSS 20B | dev sweep complete, full run pending |

exp2 asks a different kind of question from exp1 and the difference is worth naming.
exp1's answer was not in the prompt — the model had to predict a fold it was never
shown. exp2's answer *is* in the prompt: given the coordinates and a named ligand, the
contact residues follow by arithmetic, and a few lines of numpy score 1.0. So exp2
measures long-context numeric reasoning rather than structural-biology knowledge, and
its main design burden is ruling out the ways a model can produce a right-looking
answer without doing the geometry — recalling a published binding site, naming the
residue types that line pockets in general, or keying off the ligand's position in the
text. Each has a dedicated control.

That burden is already paying twice over. First, the **`sticky_prior` baseline — rank
residues by how often each *type* lines a ligand site anywhere in the PDB, take the top
K, never read a coordinate — scores F1 0.167 against random's 0.067.** Two and a half
times chance without any geometry, so the reference line for "did it read the
coordinates" is 0.167, not the random floor.

Second, the dev sweep says **GPT-OSS 20B does not do this task**: pooled F1 **0.052**,
below random, with false positives a median 14 Å from a 4 Å criterion. It declines
outright on 53% of requests (`{"contacts": []}`), burns its whole reasoning budget
without answering on another 10%, and when it does answer, 44 of 52 responses are a
single unbroken run of consecutive residue numbers. That is exp1's arithmetic sweep
again — this time in a task where the answer was in the prompt the whole time.

## Conventions

Each experiment is a self-contained directory under `experiments/` with:

* a `README.md` opening with the question and the answer, then methodology and caveats;
* a frozen, committed eval set, so a re-run scores the same proteins;
* a `test_harness.py` that validates the metric against the source project's published
  per-protein numbers **before** any API budget is spent — if the ground-truth criterion
  or candidate universe drifts, every comparison in the experiment is silently wrong, so
  that is a hard failure rather than a warning;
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
