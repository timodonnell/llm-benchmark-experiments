# exp2 — somatic variant review: can an LLM predict orthogonal validation?

**Question.** Given the read-count evidence a human analyst inspects when reviewing a
candidate somatic SNV — tumor and matched normal, per-allele quality, strand, read
geometry, local reference context — can a frontier LLM predict whether independent,
much deeper orthogonal sequencing confirms the variant? Human reviewers were measured
on exactly this task by [Barnell et al. 2019](https://www.nature.com/articles/s41436-018-0278-z):
77.4% before reading their manual-review SOP, 94.1% after.

**Answer. Only while a coverage shortcut is available.** On a randomly sampled balanced
set, gpt-oss-120b scores **94.8%** and GLM-5.3 **95.3%** — level with Barnell's post-SOP
human reviewers. But gpt-oss-120b agrees with the one-line rule `tumor VAF ≥ 0.20` on
**91.9%** of those examples, and on the subset where the rule is wrong it drops to 66.3%.

Remove the shortcut — match each validated variant to a non-validated one on depth, ALT
count and VAF — and every model collapses toward the 50% floor: gpt-oss-20b **59.7%**,
gpt-oss-120b **57.8%**, GLM-5.3 **55.6%**. All three land *below* gradient boosting
(AUROC 0.756) and below the 2018 DeepSVR classifier (AUROC 0.791) on the identical
examples, where the best LLM manages AUROC 0.576. Scale and reasoning effort do not
help: GLM-5.3 spends ~2,800 output tokens per call and finishes last.

They keep following the VAF cue after matching has made it exactly 50% accurate —
agreement 88.6% for gpt-oss-120b and **92.9%** for GLM-5.3 — and on the examples where
that cue is wrong they are right 19.1% and **13.2%** of the time. Worse than chance, in
the direction the cue points.

Giving the model the manual-review SOP, the intervention that lifted human reviewers by
16.7 points, moves gpt-oss-120b by −0.6 points on the hard set.

![benchmark accuracy](plots/benchmark_accuracy.png)

**Detailed writeup: [`WRITEUP.md`](WRITEUP.md)** — the full account, from the archaeology
through construction, results and caveats. Archaeology alone:
[`provenance/RECONSTRUCTION.md`](provenance/RECONSTRUCTION.md).

---

## What this is built from

The benchmark is built on the AML31 case — a single AML tumor/normal pair that
Washington University sequenced to ~330× whole-genome depth, then re-captured 198,814
candidate sites and sequenced them to ~1,500× to adjudicate which candidates were real.
That gives the two halves the task needs:

* **discovery evidence, shown to the model** — `bam-readcount` output over the AML31
  discovery WGS at 192,241 candidate SNVs, tumor and normal;
* **orthogonal truth, never shown** — the AML31 *platinum* (1,343) and *gold* (3,958)
  lists, derived from the deep capture data.

Neither half was easy to get. The readcount tables survive only inside the git history
of `griffithlab/DeepSVR`, whose data directory was emptied by a later cleanup, and their
row identifiers ship obfuscated. Recovering them, and cracking the obfuscation so the
counts can be joined to coordinates at all, is Milestone 1 of the work and is written up
in [`provenance/RECONSTRUCTION.md`](provenance/RECONSTRUCTION.md).

### What could not be recovered

The Barnell 300 themselves are not public and no surviving artefact identifies them;
neither are the 5,090 / 143,042 candidate manifests, the reviewers' IGVNav files, or the
30×/50× downsampled BAMs. The AML31 reads are dbGaP-controlled (`phs000159`). So:

* **this is not a reproduction of the Barnell experiment.** The 300-variant set here is
  built to the same recipe — 150 orthogonally-validated, 150 not — and is called
  `barnell_derived_300`, never "the Barnell 300".
* **there is no read-level or pileup-image representation.** Both need alignments.
  What survives is the per-allele aggregate, which is a rich structured summary but not
  a picture of a pileup.

## The benchmark

1,251 candidate SNVs, each rendered as an anonymised evidence block: candidate at
relative position 0, ±25 bp of reference context, and for tumor and normal the depth,
the four substitution allele counts, indel-supporting read count, and twelve per-allele
statistics for the reference and candidate alleles (strand split, base quality, mapping
quality, single-end mapping quality, position within read, distance to read 3′ end,
per-read mismatch rate, summed mismatch quality, post-clipping read length, q2 tail).

Every example is independently transformed: a random one-to-one map of the four
nucleotides, and reverse complementation with probability ½. That preserves match /
mismatch structure, homopolymers and repeats, allele fractions, strand balance and all
qualities, while making the locus unmatchable against a memorised genome. No
chromosome, coordinate, gene, sample id or database annotation appears in any prompt —
enforced by tests, not by intention.

Three sets:

| set | n | what it is |
|---|---|---|
| `main` | 1,000 | 500 validated / 500 not, sampled at random from the candidate universe |
| `barnell_derived_300` | 300 | a 150/150 prefix of `main`, matching Barnell's size and balance |
| `matched_hard` | 502 | 251 validated, each paired with a non-validated candidate matched on tumor depth, normal depth, tumor ALT count and tumor VAF |

`matched_hard` exists because `main` is easy: a hand-written reviewer rule gets 94.4% on
it and a logistic regression 98.5%. Matching removes the coverage shortcut — a model
given *only* the matched features scores 50.2% (AUROC 0.538) on `matched_hard` versus
91.2% (AUROC 0.930) on `main` — so anything above chance there has to come from reading
the per-allele quality evidence.

### Labels

Two systems, both computed from the orthogonal capture data and both kept in
`data/validation_private/`:

* `barnell_historical` — Barnell's own rule, positive iff in the platinum list. Its
  noise is measured rather than assumed: 2.7% of the negatives it produces are in the
  AML31 gold list, i.e. variants the project itself thought might be real.
* `strict_validation` — the primary system. Positive = platinum. Negative = tiled by the
  validation capture design, deeply sequenced, and in neither platinum nor gold.
  Gold-but-not-platinum candidates are **excluded**, not called negative.

Thresholds live in [`configs/labels.yaml`](configs/labels.yaml) and were chosen after
looking at the empirical distributions (`scripts/03_explore_label_distributions.py`).

On the benchmark sets the two systems agree on every example, because the sampling
excluded the gold-only candidates that are the only place they can differ. Re-scoring
under `barnell_historical` reproduces the strict-label table exactly
(`score.py --label-system barnell_label`). The 2.7% disagreement figure describes the
candidate universe, not the sampled benchmark.

## Baselines

Three families, so an LLM number can be read in context:

* **heuristics** — single thresholds a reviewer could apply by eye;
* **classical ML** — logistic regression / random forest / gradient boosting over the
  same structured features, trained on candidates strictly disjoint from every benchmark
  example;
* **DeepSVR** — the published classifier from
  [Ainscough et al. 2018](https://www.nature.com/articles/s41588-018-0257-y), run on its
  own shipped weights. The architecture is a plain tanh MLP, so the forward pass is
  reimplemented in numpy and no deep-learning runtime is needed.

The DeepSVR baseline doubles as the harness check. Before any API budget is spent,
`scripts/08_validate_deepsvr_baseline.py` reruns DeepSVR's own AML31 analysis over our
rebuilt feature table and must land near its published figure. It scores **AUROC 0.9657
against a published 0.970** — which validates the whole upstream chain at once: the
readcount parser, the obfuscation codec, the coordinate join, the platinum join, the
feature naming and ordering, and the numpy forward pass. If that check fails, nothing
downstream is trustworthy.

## Results

Accuracy on balanced sets, so chance is 0.5 throughout. Full tables with confidence
intervals, sensitivity, specificity, MCC, AUROC, AUPRC, Brier and calibration:
[`data/results/summary.md`](data/results/summary.md).

### `main` — 1,000 examples, random balanced sample

(GLM-5.3 was run on the 300-example subset below rather than all 1,000; see the note
after the `matched_hard` table.)

| | accuracy | 95% CI | AUROC |
|---|---|---|---|
| logistic regression | 0.985 | 0.978–0.992 | 0.991 |
| random forest | 0.976 | 0.967–0.985 | 0.996 |
| **gpt-oss-20b** (SOP prompt) | **0.972** | 0.961–0.982 | 0.989 |
| **gpt-oss-120b** (SOP prompt) | **0.948** | 0.934–0.962 | 0.986 |
| *human reviewers, after SOP* | *0.941* | — | — |
| reviewer-style rule (5 thresholds) | 0.944 | 0.930–0.958 | 0.928 |
| DeepSVR (pretrained, tuned threshold) | 0.937 | 0.921–0.952 | 0.973 |
| **gpt-oss-120b** (no SOP) | **0.935** | 0.920–0.950 | 0.987 |
| matched-features-only probe | 0.912 | 0.895–0.929 | 0.930 |
| `tumor VAF ≥ 0.20` | 0.911 | 0.894–0.929 | 0.928 |
| *human reviewers, before SOP* | *0.774* | — | — |

### `matched_hard` — 502 examples, negatives matched on depth / ALT count / VAF

| | accuracy | 95% CI | AUROC |
|---|---|---|---|
| DeepSVR (pretrained, tuned threshold) | 0.699 | 0.659–0.737 | 0.791 |
| `tumor ALT MAPQ ≥ 55` | 0.659 | 0.618–0.699 | 0.772 |
| reviewer-style rule | 0.639 | 0.600–0.681 | 0.513 |
| random forest | 0.633 | 0.590–0.675 | 0.750 |
| logistic regression | 0.625 | 0.582–0.669 | 0.677 |
| gradient boosting | 0.606 | 0.562–0.647 | 0.756 |
| **gpt-oss-20b** (SOP prompt) | **0.597** | 0.553–0.639 | 0.574 |
| **gpt-oss-120b** (no SOP) | **0.584** | 0.538–0.627 | 0.570 |
| **gpt-oss-120b** (SOP prompt) | **0.578** | 0.534–0.622 | 0.557 |
| **GLM-5.3** (SOP prompt) | **0.556** | 0.515–0.604 | 0.576 |
| matched-features-only probe | 0.502 | 0.460–0.546 | 0.538 |
| `tumor VAF ≥ 0.20` | 0.500 | 0.458–0.544 | 0.513 |

GLM-5.3 was run on `barnell_derived_300` and `matched_hard` only, and returned no
parseable answer for 8% of calls — 32 hit the 24,000-token cap while still reasoning,
22 came back as empty streams. Those are excluded from its metrics and reported as a
parse rate rather than scored as negatives, which if anything flatters it.

### `barnell_derived_300` — 300 examples, Barnell's size and balance

| | accuracy | 95% CI | parse rate |
|---|---|---|---|
| logistic regression | 0.987 | 0.973–0.997 | — |
| **gpt-oss-20b** | **0.963** | 0.940–0.983 | 1.000 |
| **GLM-5.3** | **0.953** | 0.927–0.974 | 0.919 |
| reviewer-style rule | 0.947 | 0.920–0.970 | — |
| **gpt-oss-120b** | **0.943** | 0.913–0.967 | 1.000 |
| DeepSVR (tuned threshold) | 0.943 | 0.917–0.970 | — |
| *human reviewers, after SOP* | *0.941* | — | — |
| *human reviewers, before SOP* | *0.774* | — | — |

The matched-features-only probe is the control that says the matching worked: a
logistic regression given nothing but the four matched features scores 0.912 on `main`
and 0.502 on `matched_hard`.

### What is producing the score

`scripts/10_diagnostics.py`, on `matched_hard`, where `tumor VAF ≥ 0.20` is exactly 50%
accurate by construction:

| | agreement with the VAF rule | accuracy where it is wrong |
|---|---|---|
| gpt-oss-120b (no SOP) | 0.861 | 0.223 (0.171–0.275) |
| gpt-oss-120b (SOP) | 0.886 | 0.191 (0.143–0.239) |
| gpt-oss-20b (SOP) | 0.900 | 0.196 (0.148–0.248) |
| GLM-5.3 (SOP) | 0.929 | **0.132** (0.090–0.175) |

and on `main`, where the same rule is 91.1% accurate:

| | accuracy | agreement with the VAF rule | accuracy where it is wrong |
|---|---|---|---|
| gpt-oss-120b (SOP) | 0.948 | 0.919 | 0.663 (0.562–0.753) |
| gpt-oss-20b (SOP) | 0.972 | 0.917 | 0.809 (0.719–0.888) |

Every model calls 83–88% of `matched_hard` somatic: sensitivity 0.90–0.98, specificity
0.22–0.27. They are not weighing artifact evidence against allele fraction; they are
mostly reading allele fraction.

Asked additionally to name the artifact patterns it sees (`v3_tags`), accuracy is
unchanged at 0.584 — and on the 186 artifacts it wrongly calls somatic it still reports
"multiple mismatches" 85 times. It names the evidence and then does not act on it.

### What signal actually survives the matching

The `matched_hard` task is hard for a reason worth stating, because it qualifies the
comparison against the classical baselines. After matching, the features that still
separate the classes are locus-level mapping-quality statistics, and the separations
are small in absolute terms:

| feature | validated (median) | not validated (median) | separation AUC |
|---|---|---|---|
| tumor ALT single-end MAPQ | 36.83 | 35.88 | 0.820 |
| normal REF single-end MAPQ | 36.69 | 36.15 | 0.801 |
| normal REF mapping quality | 58.62 | 56.70 | 0.788 |
| tumor ALT mapping quality | 59.39 | 57.77 | 0.772 |
| tumor REF summed mismatch quality | 1.89 | 3.03 | 0.688 |
| *tumor VAF (matched)* | *0.454* | *0.449* | *0.513* |

Full table: [`data/results/matched_hard_feature_separation.csv`](data/results/matched_hard_feature_separation.csv).

Two things follow. First, the matched negatives are mostly WGS artifacts in slightly
harder-to-map regions — Barnell's `LM` and `HDR` patterns — which is the right kind of
difficulty. Second, the residual signal is *distributional*: telling 57.8 from 59.4 mean
MAPQ requires knowing the population distribution, which a trained classifier gets from
its training set and a zero-shot reader does not get at all. So "the LLM scores below
gradient boosting" is partly a calibration gap, not purely a reasoning failure. The
sub-chance 13–22% on the VAF-rule-wrong subset is not explained that way, though: that
is the model following a cue that has been made uninformative.

It also means the residual difficulty is partly *locus*-level rather than
*candidate*-level — "is this a hard-to-map position?" as much as "is this candidate an
artifact?". A future version with read-level evidence would separate the two.

### Prompt and sampling effects

* **SOP prompt.** +1.3 points on `main` (CIs overlap), −0.6 points on `matched_hard`.
  The intervention worth +16.7 points to human reviewers does nothing here.
* **Run-to-run.** Three sampled repeats (temperature 0.7) of the whole `matched_hard`
  set: 10.2% of examples got different calls across repeats; single-run accuracy ranged
  0.574–0.594 (sd 0.010); majority vote 0.578. Differences below ~1 point are noise.
* **Parsing.** 100% of gpt-oss responses were valid JSON in the required schema; no
  fallback parsing was needed. GLM-5.3 returned nothing parseable for 8% of calls (32
  hit the 24,000-token cap while still reasoning, 22 were empty streams); those are
  excluded from its metrics rather than scored as negatives.

**API spend.** $18.48 in total: $2.81 for the two gpt-oss models over all 1,251
examples, both prompt variants, the repeat runs and the tag run — and **$15.67 for
GLM-5.3 alone** over 802 examples, because it emits ~2,800 output tokens per call. That
overran the ~$15 that had been agreed for two frontier models, so DeepSeek-V4-Pro was
dropped and GLM-5.3 was finished rather than abandoned at 82% coverage. `cost.py`
recomputes this from the recorded token counts.

## Caveats

1. **Not a Barnell reproduction.** Different candidate universe, different variants,
   different genome build, and evidence at ~300×/~120× rather than Barnell's downsampled
   50×/30×. Barnell's 77.4% / 94.1% are a reference point, not a head-to-head.
2. **The candidate universe is an approximation.** Barnell's universe was
   `MuTect ∪ VarScan`; ours is an explicit prefilter over the discovery read counts,
   because the caller output is not public.
3. **Labels are strong but not perfectly orthogonal.** AML31's platinum definition drew
   on multiple platforms, not the capture data alone. Barnell inherited the same
   coupling.
4. **Negatives rest on absence from the gold list**, not on reading validation read
   counts directly — those live in AML31 Supplemental Dataset 2, which is dbGaP-only.
5. **No read-level or image representation**, as above.
6. **`matched_hard` negatives are unrepresentative by construction.** They are the
   non-validated candidates that most resemble validated ones. That is the point, but it
   means `matched_hard` accuracy is not an estimate of real-world review accuracy.
7. **One frontier model, two sets.** GLM-5.3 covers `barnell_derived_300` and
   `matched_hard` only; DeepSeek-V4-Pro was dropped on cost. The three models tested
   span 20B to a frontier reasoning model and agree closely, but this is not a survey.
8. **No new human baseline.** Comparing against fresh reviewers on *these* examples
   would settle how much of the difficulty is real; that needs people, not compute.

## Layout

```
WRITEUP.md        the detailed account of the whole project
configs/          label rules (labels.yaml), benchmark composition and rendering (benchmark.yaml)
provenance/       RECONSTRUCTION.md, sources.tsv (checksums), repo commits
scripts/          00-10, the construction pipeline in order
src/              deepsvr_codec, readcounts, labels, anonymize, render_text,
                  deepsvr_model, scoring
tests/            codec, anonymization, leakage, render integrity — the mandatory checks
sweep.sh          the evaluation sweep as it was run
cost.py           API spend, recomputed from the recorded token counts
prompts.py        three prompt variants
run_eval.py       model sweep (Together AI, no tools)
score.py          joins responses to private labels; the only place the halves meet
summarize.py      combined table and figure
```

Data is gitignored: `data/raw/` (recovered inputs), `data/processed/` (candidate table,
benchmark ids), `data/validation_private/` (labels, transform metadata),
`data/benchmark_public/` (rendered examples). Rebuild with:

```bash
python scripts/00_extract_deepsvr_history.py
python scripts/02_build_candidates.py
python scripts/05_sample_benchmark.py
python scripts/06_render_examples.py
python scripts/08_validate_deepsvr_baseline.py   # must pass before spending budget
python scripts/09_run_baselines.py
```
