# exp2 — building a somatic variant review benchmark from a fifteen-year-old cancer genome, and what frontier LLMs do on it

A full account of the work: what was attempted, what was recoverable, how the benchmark
was constructed, what the models scored, what those scores actually measure, and where
the whole thing stops being trustworthy.

The short version is in [`README.md`](README.md). The archaeology is in
[`provenance/RECONSTRUCTION.md`](provenance/RECONSTRUCTION.md). This document is the
long form, written so that someone who has never seen the project can follow every
decision and check every number.

---

## Contents

1. [The question](#1-the-question)
2. [Why AML31](#2-why-aml31)
3. [Part I — Archaeology](#part-i--archaeology)
   - [3.1 What was searched](#31-what-was-searched)
   - [3.2 The DeepSVR pack still holds everything](#32-the-deepsvr-pack-still-holds-everything)
   - [3.3 Breaking the row-id obfuscation](#33-breaking-the-row-id-obfuscation)
   - [3.4 The "835 AML31 sites" are not the Barnell 300](#34-the-835-aml31-sites-are-not-the-barnell-300)
   - [3.5 What `readcounts.zip` actually is](#35-what-readcountszip-actually-is)
   - [3.6 What is permanently gone](#36-what-is-permanently-gone)
4. [Part II — Construction](#part-ii--construction)
   - [4.1 The wall between discovery and validation](#41-the-wall-between-discovery-and-validation)
   - [4.2 The candidate table](#42-the-candidate-table)
   - [4.3 Two label systems](#43-two-label-systems)
   - [4.4 Choosing the candidate universe](#44-choosing-the-candidate-universe)
   - [4.5 Benchmark sets, and why `matched_hard` exists](#45-benchmark-sets-and-why-matched_hard-exists)
   - [4.6 The evidence representation](#46-the-evidence-representation)
   - [4.7 Anonymisation](#47-anonymisation)
   - [4.8 The mandatory checks](#48-the-mandatory-checks)
5. [Part III — Baselines and the harness check](#part-iii--baselines-and-the-harness-check)
6. [Part IV — Results](#part-iv--results)
   - [6.1 Headline numbers](#61-headline-numbers)
   - [6.2 What is producing the score](#62-what-is-producing-the-score)
   - [6.3 The mechanistic-tag task](#63-the-mechanistic-tag-task)
   - [6.4 Run-to-run variability](#64-run-to-run-variability)
   - [6.5 What signal survives the matching](#65-what-signal-survives-the-matching)
7. [Part V — Interpretation](#part-v--interpretation)
8. [Part VI — Decisions, costs and things that went wrong](#part-vi--decisions-costs-and-things-that-went-wrong)
9. [Part VII — What is left](#part-vii--what-is-left)
10. [Appendix — rebuilding from scratch](#appendix--rebuilding-from-scratch)

---

## 1. The question

When a cancer sequencing pipeline emits a candidate somatic mutation, a human analyst
usually looks at the raw evidence before anyone acts on it. They open the tumor and
matched-normal alignments and ask: do the reads supporting this allele look like real
reads, or like an artifact? Are they balanced across strands, or all pointing one way?
Do they sit in the middle of their reads, or bunched at the ends where error rates
spike? Is the base quality of the variant base as good as the reference base beside it?
Is the locus even mappable? Is there a homopolymer run next door?

That job — *somatic variant refinement*, or manual review — is a recognised bottleneck,
and in 2019 Barnell et al. wrote a standard operating procedure for it and measured how
much the SOP helped. Four novice reviewers classified a balanced set of 300 candidate
variants from a single well-characterised tumor, before and after reading the SOP.
Ground truth was independent, much deeper orthogonal sequencing of the same tumor.
Accuracy went from **77.4% to 94.1%**.

That is an unusually good setup for testing a model, because it is a real task with a
published human number on a balanced binary problem. The question here:

> Given the same evidence a reviewer inspects, can a frontier LLM predict whether
> independent orthogonal sequencing confirms the candidate?

No tools, no web, no variant databases — just the evidence in the prompt.

## 2. Why AML31

Barnell's test case is AML31: a single acute myeloid leukemia patient whose tumor,
relapse and matched normal skin were sequenced exhaustively by Washington University's
McDonnell Genome Institute and published as
[Griffith et al. 2015](https://doi.org/10.1016/j.cels.2015.08.015). The design is what
makes it useful:

```
AML31 primary tumor + matched normal skin
        │
        ├── whole-genome sequencing to ~330x tumor / ~120x normal
        │     seven independent SNV callers
        │     371,976 candidate somatic SNVs
        │
        ├── filter, then design a custom NimbleGen capture reagent
        │     198,814 sites selected for deep validation
        │     probes designed for 191,988 of them
        │
        ├── capture + sequence those sites to ~1,500x
        │     multiple libraries, platforms, aligners, timepoints
        │
        └── adjudicate
              platinum list   1,343 SNVs   high-confidence real
              gold list       3,958 SNVs   platinum + 2,615 "potentially real"
```

So there are two genuinely separate readouts of the same variants: the ordinary-depth
discovery WGS, and the ultra-deep orthogonal capture. That is exactly the structure a
benchmark needs — one side to show the model, the other to keep hidden and score
against.

---

# Part I — Archaeology

The plan for this project said, correctly, not to start by downloading hundreds of
gigabytes of sequencing data. First find out what survives.

## 3.1 What was searched

| repository | commit | outcome |
|---|---|---|
| `griffithlab/DeepSVR` | `edaf6ed5` | **rich** — the data directory was emptied by later "Clean up repo" commits, but every blob is still reachable in the pack |
| `griffithlab/igvnav` | `8df35a6e` | **nothing** — 26 commits, all application code and a bundled macOS build; the only data file is a 44-row `test/sample.bed` unrelated to AML31 |
| `chrisamiller/aml31SuppSite` | `4f7560b7` | **useful** — the AML31 supplementary website, including the capture design BED |
| Barnell 2019 supplementary material (PMC6450397) | — | **nothing** — two files, a one-page inter-reviewer correlation table and a figure supplement. No variant list. |
| ENA / SRA for `SRR2470200`, `SRR2177258` | — | *"Protected file(s). Go to dbGaP"* |

The commit the plan named as the pre-cleanup state,
`8fe4f0acdc82657df0086ad95d510bbd8d3aa586`, does not exist in the public repository —
it was removed by a history rewrite (the log contains a run of commits titled
`revert to clean out files with bfg`). It turned out not to matter: the blobs it
referenced are still reachable from `b7df711` and `a6c5f9c`, and
[`scripts/00_extract_deepsvr_history.py`](scripts/00_extract_deepsvr_history.py) pins
each one by blob sha so extraction is reproducible regardless of what upstream does
next.

## 3.2 The DeepSVR pack still holds everything

`git rev-list --objects --all` plus `git cat-file --batch-all-objects` gives every
reachable object with its path and size. Cross-referencing that against the historical
file list turned up, intact:

| file | size | what it is |
|---|---|---|
| `data/aml31/AML31/readcounts.zip` | 30.6 MB | `bam-readcount` output, tumor + normal, at 192,241 AML31 sites |
| `data/aml31/train.pkl` | 98.0 MB | DeepSVR features for those same 192,241 sites |
| `data/aml31/AML31_data.pkl` | 92.7 MB | 198,814 rows — the full validation-target count |
| `data/aml31/Supplemental_Dataset_3-PlatinumSnvList.tsv` | 516 KB | the 1,343 platinum SNVs |
| `data/aml31/…PlatinumSnvList_annotate.txt` | 513 KB | the same rows, with plaintext coordinates |
| `data/training_data.pkl` / `_preprocessed.pkl` | 22 MB each | 41,832 manually reviewed variants across 441 samples |
| `data/DeepSVR_Classifier/training_data_features.pkl` | 21.4 MB | the same 41,832 rows with a **plaintext** index |
| `data/sites_per_sample` | 11 KB | per-sample row counts — source of the "835 AML31 sites" figure |
| `notebooks/AML31 validation analysis.ipynb` | 168 KB | DeepSVR's own AML31 analysis, with outputs preserved |

Every one is recorded with its sha256 in [`provenance/sources.tsv`](provenance/sources.tsv).

## 3.3 Breaking the row-id obfuscation

Three of the recovered files ship with their row identifiers obfuscated. DeepSVR's own
`PrepareData` builds an index of the form

```
H_KA-452198~10:105734402-105734402C>-
 └ sample  └ chrom : start - stop REF > ALT
```

but `training_data.pkl`, `aml31/train.pkl` and the platinum TSV instead contain

```
dDkLRGE= BER9RmBHYnALDWMcYEhIaQdGf0URSRU=
```

Without coordinates none of the read-count tables can be joined to anything — not to
the platinum list, not to a reference genome, not to each other. So this had to be
solved before the project could proceed at all.

**The crack.** The platinum list survives in two forms in the same repository: the
obfuscated `Supplemental_Dataset_3-PlatinumSnvList.tsv` and
`…PlatinumSnvList_annotate.txt`, which carries the same 1,343 rows in the same order
with plaintext names like `AML~1:568840-568840A>T`. Base64-decoding the first row's id
gives 18 bytes; the plaintext coordinate `1:568840-568840A>T` is 18 characters. XOR the
two:

```python
enc = base64.b64decode('BE5yQWhPZnIUAGcJaUxIGAsg')   # 18 bytes
pt  = b'1:568840-568840A>T'                          # 18 bytes
bytes(a ^ b for a, b in zip(enc, pt))
# b'5tGwPwRB95Q1QxxY5t'   -> a repeating 16-byte key: 5tGwPwRB95Q1QxxY
```

The encoding is base64 over a repeating-key XOR with `5tGwPwRB95Q1QxxY`, and the `~`
separating sample from coordinate became a space with each half encoded independently.

**The verification.** A key recovered from one file could be a coincidence, so it is
checked against an independent artefact. DeepSVR also shipped
`data/DeepSVR_Classifier/training_data_features.pkl` — the *same 41,832 rows* as
`training_data.pkl`, with a plaintext index. Decoding one reproduces the other exactly,
row for row:

```
training_data_preprocessed.pkl rows: 41,832
DeepSVR_Classifier/training_data_features.pkl rows: 41,832
decoded obfuscated index == plaintext index (row for row): True
```

That is [`tests/test_deepsvr_codec.py`](tests/test_deepsvr_codec.py), and it runs on
every test invocation.

Two things worth saying plainly. This is not a security matter: the obfuscation is
cosmetic, and the coordinates it hides are published in plaintext on the AML31
supplementary website and in the paper's own supplement. Decoding only makes the tables
*usable*. And the key is committed in
[`src/variant_review_eval/deepsvr_codec.py`](src/variant_review_eval/deepsvr_codec.py)
with this reasoning written next to it, so nobody has to rediscover it.

## 3.4 The "835 AML31 sites" are not the Barnell 300

`data/sites_per_sample` records `H_KA-452198  835`, and the plan flagged this as the
most likely candidate for a surviving trace of the Barnell experiment. It is not.
Decoded ([`scripts/01_audit_deepsvr_history.py`](scripts/01_audit_deepsvr_history.py)):

```
rows                     832   (835 before de-duplication)
  SNVs                    16
  indels                 816
manual-review calls      f 786   g 22   a 15   s 9
reviewers                reviewer_2 only  (832 / 832)
in the platinum list       5
in the 192,241-site table  7
```

Barnell's 300 were SNVs, balanced 150 platinum / 150 non-platinum, reviewed by four
reviewers. This set is 98% indels, 94% `fail`, single-reviewer, and almost disjoint from
the platinum list. It belongs to DeepSVR's training corpus, not to the Barnell
experiment. Under the evidence standard the plan set out — *do not call a set the
Barnell 300 merely because it has roughly the right number of rows* — this fails on
every criterion.

## 3.5 What `readcounts.zip` actually is

```
readcounts/AML31.sites             192,241 rows   chrom, start, stop
readcounts/AML31_tumor.readcounts  192,241 rows   bam-readcount, same order
readcounts/AML31_normal.readcounts 192,241 rows   bam-readcount, same order
```

Depth distribution: **tumor median 303×, normal median 119×**.

That identifies it. The AML31 site states the project produced ">300× whole genome
coverage", and its methods describe the validation capture as ~1,500×. These are the
**discovery WGS** read counts, not the validation capture — which is exactly the side of
the wall we want visible to the model. It is 6× deeper than Barnell's downsampled
50×/30×, which is a real difference and is recorded as a caveat.

Two follow-on findings:

* `data/aml31/train.pkl` covers the same 192,241 sites and, once decoded, supplies the
  **REF and ALT alleles**, which `AML31.sites` alone does not have. But every continuous
  feature in it is min–max normalised by DeepSVR's `PrepareData`, so raw counts are not
  recoverable from the pickle. The pipeline therefore takes alleles from the pickle and
  counts from the raw `.readcounts` files.
* `data/aml31/AML31_data.pkl` has exactly **198,814** rows — the AML31 validation-target
  count — but a bare `RangeIndex`. Its coordinates were dropped, so the 6,573 rows it
  holds beyond the 192,241 cannot be identified. Dead end.

## 3.6 What is permanently gone

| object | status |
|---|---|
| Barnell's 300 reviewed variants | never published; in no surviving artefact |
| Barnell's 5,090 / 143,042 candidate manifests | never published |
| the four reviewers' IGVNav output files | never published; not in `igvnav` history |
| 30×/50× GRCh38 downsampled BAMs | never deposited |
| AML31 Supplemental Dataset 1 (371,976 calls, per-caller) | dbGaP `phs000159` |
| AML31 Supplemental Dataset 2 (198,814 sites, validation read counts) | dbGaP `phs000159` |
| AML31 WGS reads | dbGaP `phs000159` |

Dataset 2 is the painful one. It is the per-site orthogonal read-count table; with it,
negative labels could be derived from raw validation evidence rather than from
membership of the gold list. Only the *column definitions* for it are public.

**Two consequences, both structural:**

1. **The Barnell experiment cannot be reproduced.** Recreating `MuTect ∪ VarScan` on
   30×/50× downsampled GRCh38 BAMs requires the BAMs. The plan's count assertions
   (143,042 / 5,090 / 1,186 / 3,904) cannot be evaluated at all, let alone asserted. No
   set built here is called the Barnell 300.
2. **There is no read-level or pileup-image representation.** Both need alignments. What
   survives is `bam-readcount`'s per-allele aggregate.

What survives is still the experiment in substance: ordinary discovery sequencing
evidence in, independent orthogonal validation as hidden truth.

---

# Part II — Construction

## 4.1 The wall between discovery and validation

The single rule the whole design serves: **the model sees discovery evidence; validation
evidence exists only to make labels.** That is enforced by directory layout, not by
discipline.

```
data/
├── processed/
│   ├── candidates.parquet      discovery read counts. No labels. Asserted at build time.
│   └── benchmark_ids.parquet   variant ids + set membership. Nothing else.
├── benchmark_public/
│   └── examples.jsonl          rendered prompts. What models see.
└── validation_private/
    ├── labels.parquet          platinum / gold / capture counts, all 192,241 sites
    ├── labels_private.parquet  labels for the 1,251 benchmark examples
    └── transform_metadata.parquet   the only map from example_id back to a locus
```

`scripts/06_render_examples.py` reads `benchmark_ids.parquet`, `candidates.parquet`, the
raw read counts and the reference FASTA. It never opens `validation_private/`.
`score.py` is the only place the two halves meet, and it does so after the model has
answered.

The build script asserts the wall rather than trusting it:

```python
leak = [c for c in loci.columns if any(
    k in c.lower() for k in ("platinum", "gold", "valid", "label", "truth"))]
assert not leak, f"label-bearing columns leaked into candidates.parquet: {leak}"
```

## 4.2 The candidate table

[`scripts/02_build_candidates.py`](scripts/02_build_candidates.py) produces
`candidates.parquet`: 192,241 rows × 69 columns.

* **Loci** come from the decoded `aml31/train.pkl` index: chrom, 1-based position, REF,
  ALT, GRCh37. All SNVs, all unique on `(chrom, pos, ref, alt)`.
* **Read counts** are parsed from the raw `bam-readcount` files by
  [`src/variant_review_eval/readcounts.py`](src/variant_review_eval/readcounts.py),
  whose field order mirrors DeepSVR's own parser so the two stay comparable. For tumor
  and normal separately: total depth, per-allele counts for all four bases, indel-
  supporting reads, and thirteen metrics each for the REF and ALT alleles.
* **A coordinate-integrity check** runs at build time: for all 192,241 candidates, the
  reference base `bam-readcount` reported equals the candidate's REF allele. 192,241 /
  192,241. This is an independent confirmation that the decoded coordinates are right —
  a decoding error would have desynchronised the join and this check would have
  collapsed.

Labels go to a separate file, `data/validation_private/labels.parquet`:

```
platinum loci                            1,343
gold loci (platinum ⊂ gold)              3,944 unique (3,958 rows, 14 duplicate annotations)
platinum present in the candidate set    1,336   (99.5%)
gold present in the candidate set        3,879
tiled by the validation capture design 191,477   of 192,241
```

The 764 candidates not tiled by the capture design have no orthogonal evidence either
way. They are excluded from the benchmark rather than called negative.

## 4.3 Two label systems

Both are written in [`configs/labels.yaml`](configs/labels.yaml), not hard-coded.

**`barnell_historical`** — Barnell's own rule, reproduced exactly so results are
comparable with the historical experiment, noise and all:

```
positive = in the AML31 platinum list
negative = not in the AML31 platinum list
```

Its noise is *measured*, not assumed. Within the candidate universe defined below,
**2.7% of the negatives this rule produces are in the AML31 gold list** — variants the
project itself considered potentially real.
[`scripts/04_candidate_universe_stats.py`](scripts/04_candidate_universe_stats.py)
prints this across a sweep of prefilter settings; it sits between 1.9% and 2.9%
throughout.

**`strict_validation`** — the primary system:

| class | rule | rationale |
|---|---|---|
| POSITIVE | in the platinum list | platinum required deep validation coverage, significant tumor-vs-normal enrichment across independent libraries and aligners, and passing expert manual review |
| NEGATIVE | tiled by the capture design, and in neither platinum nor gold | the site was deeply sequenced and the AML31 project's own adjudication placed it in neither list |
| EXCLUDE | gold but not platinum | potentially real, unconfirmable — calling these false positives is precisely the error to avoid |
| EXCLUDE | not tiled by the capture design | no orthogonal evidence exists |

On the sampled benchmark sets the two systems **agree on every example**, because the
sampling excludes the gold-only candidates that are the only place they can differ.
Re-scoring under `barnell_historical` reproduces the strict-label table exactly
(`score.py --label-system barnell_label`). The 2.7% figure describes the universe, not
the benchmark.

## 4.4 Choosing the candidate universe

Barnell's universe was `MuTect ∪ VarScan` on downsampled BAMs. Those calls are not
public and cannot be regenerated. So the universe here is an explicit prefilter over
the discovery read counts — an approximation, named as one everywhere it appears:

```yaml
candidate_universe:
  min_tumor_depth: 20
  min_normal_depth: 10
  min_tumor_alt_count: 3       # MuTect and VarScan both need a few ALT reads
  max_normal_vaf: 0.01         # somatic callers reject appreciable normal support
  require_readcount_ref_match: true
```

That leaves **36,543** candidates: 1,267 platinum, 33,956 strict-negative, 1,320
excluded. Platinum recall is 94.8% — the filter keeps almost every real variant while
discarding the bulk of obvious junk.

The thresholds were chosen after looking at the distributions, not before.
[`scripts/03_explore_label_distributions.py`](scripts/03_explore_label_distributions.py)
prints tumor/normal depth, ALT count, VAF, base quality, mapping quality, position
within read and mismatch rate for platinum, gold-only and other candidates, and writes
[`plots/label_group_distributions.png`](plots/label_group_distributions.png).

## 4.5 Benchmark sets, and why `matched_hard` exists

Composition is in [`configs/benchmark.yaml`](configs/benchmark.yaml); selection is
deterministic given `random_seed: 20260908`.

| set | n | construction |
|---|---|---|
| `main` | 1,000 | 500 platinum / 500 strict-negative, sampled at random from the universe |
| `barnell_derived_300` | 300 | a deterministic 150/150 prefix of `main` — Barnell's size and balance |
| `pilot_100` | 100 | a 50/50 prefix, for the difficulty pilot |
| `matched_hard` | 502 | 251 platinum positives, each paired with a non-validated candidate matched on tumor depth, normal depth, tumor ALT count and tumor VAF |

`main` turned out to be easy — which the plan anticipated and told us to check for. A
hand-written five-threshold "reviewer-style rule" scores 94.4% on it; a logistic
regression scores 98.5%; the one-line rule `tumor VAF ≥ 0.20` scores 91.1%. That is
squarely in the plan's *">95% → likely too easy; construct matched-hard examples"*
regime.

So `matched_hard` matches each positive to the nearest unused negative within tolerance
on the four statistics that would otherwise give the answer away (greedy nearest-
neighbour, tolerances in `configs/labels.yaml`). 251 of 300 positives found a match;
the rest are dropped so the set stays exactly balanced.

`normal_var_count` is deliberately **not** matched. Absence of the allele from the
normal is legitimate somatic evidence a reviewer is supposed to use, and the universe
prefilter already caps normal support for every candidate.

**The control that says the matching worked.** A logistic regression given *only* the
four matched features scores:

| | `main` | `matched_hard` |
|---|---|---|
| accuracy | 0.912 | **0.502** |
| AUROC | 0.930 | **0.538** |

Chance. Anything above chance on `matched_hard` has to come from reading the per-allele
quality evidence.

**A second integrity check**: examples must be independent draws, not a handful of
repeat regions, because nearby candidates share a pileup. Every set spans 23–24
chromosomes with essentially no within-1 kb neighbours (`matched_hard`: zero).
`tests/test_no_leakage.py::test_examples_are_not_genomically_clustered`.

## 4.6 The evidence representation

Each example is a text block. Here is a real one (transformed, as all are):

```
CANDIDATE
  position: 0
  reference allele: C
  candidate alternate allele: T

REFERENCE SEQUENCE (positions -25 to +25, candidate at 0)
  CTATACTAGAGCTTTTTTTTTTTTA [C] CTTGGTTTTGTTTTAAGGGTTTGTT

TUMOR
  total depth: 319
  substitution allele counts: A=0  C=302  G=0  T=13
  reads supporting an insertion or deletion here: 4
  reference allele C: 302 reads (fraction 0.9467)
    reads on forward strand: 133
    reads on reverse strand: 169
    mean base quality: 32.31
    mean mapping quality: 56.80
    mean single-end mapping quality: 34.66
    mean position within read (0 = read end, 1 = read centre): 0.52
    mean distance to read 3' end (fraction of read): 0.33
    mean per-read mismatch rate: 0.03
    mean summed mismatch quality per read: 13.71
    mean read length after clipping: 77.29
    reads containing a q2 tail: 232
    mean distance to q2 tail start: 0.26
  candidate allele T: 13 reads (fraction 0.0408)
    reads on forward strand: 13
    reads on reverse strand: 0
    mean base quality: 17.77
    ...
```

That example is a textbook artifact and a good illustration of what the representation
can carry: 13 ALT reads *all* on the forward strand, mean base quality 17.8 against
32.3 for the reference base at the same position, mean position-within-read 0.03 (right
at the read ends), and a 12-base homopolymer immediately upstream. Four converging
signals, all visible.

The thirteen per-allele statistics are `bam-readcount`'s, relabelled in plain English,
with a glossary in the prompt. Between them and the ±25 bp of reference context they
cover most of Barnell's artifact vocabulary directly: `D` (strand bias), `E` (end of
read), `LM` (low mapping quality), `MM` (multiple mismatches), `LVF`, `LCT`, `LCN`,
`NCN`, `TN` (tumor in normal), `MV` (multiple variants), `AI` (adjacent indel), and the
repeat-context tags `MN`, `DN`, `TR`. The tags that genuinely need alignments — `SSE`
(same start/end), `SI`/`SIO` (short insert), `HDR` — are not recoverable.

## 4.7 Anonymisation

Models may have memorised AML31 or the human genome. Each example is independently
transformed, deterministically from a private salt plus its own variant id:

* a **random one-to-one map of the four nucleotides**, applied consistently to the
  reference context, the REF allele, the ALT allele and every per-allele count;
* **reverse complementation with probability ½**, which reverses the context, complements
  every base, and **swaps the forward/reverse strand counts** — because a read that
  aligned to the plus strand of the original locus aligns to the minus strand of the
  flipped one.

Everything a reviewer reasons about is preserved: match/mismatch structure, homopolymers
and repeats, allele fractions, strand balance, base and mapping qualities, read
geometry. Per-read geometry (`avg_pos_as_fraction`, `avg_distance_to_effective_3p_end`)
is measured *within* each read and is therefore invariant under flipping the locus.

One subtlety worth recording: one of the 24 permutations composed with no flip leaves
the sequence completely untouched, which would hand a model the real genomic sequence.
The draw redraws in that case. Observed across the 1,251 examples: all 24 permutations
used, 616 flipped / 635 not, zero untransformed.

Nothing else identifying appears: no chromosome, no absolute coordinate, no gene,
transcript, dbSNP or COSMIC id, no sample name or accession. Example ids are
`sha256(salt | id | variant_uid)[:16]`.

## 4.8 The mandatory checks

29 tests, all passing. The ones that matter:

| test | what it would catch |
|---|---|
| `test_decodes_to_deepsvrs_own_plaintext_index` | a wrong obfuscation key — checked against 41,832 independently-published plaintext rows |
| `test_platinum_ids_decode_to_the_published_coordinates` | the same, against the AML31 supplement |
| `test_no_validation_terms_in_prompts` | any of `platinum`, `gold`, `validated`, `validation`, `orthogonal`, `capture`, `truth`, `label` in a prompt |
| `test_no_identity_terms_in_prompts` | `aml31`, `h_ka`, `452198`, accessions, `grch37/38`, `hg19`, `dbsnp`, `cosmic`, `wustl`, `deepsvr`, `phs000159` |
| `test_no_absolute_coordinate_in_prompts` | the example's real genomic position appearing as any number in its own prompt |
| `test_prompt_fields_are_whitelisted` | any field beyond `example_id`, `render_version`, `evidence`, `set_*` |
| `test_public_id_file_carries_no_labels` | a label column sneaking into the public id file |
| `test_allele_counts_survive_the_transform` | anonymisation corrupting the counts — re-derived from the raw read-count files for 60 real examples |
| `test_strand_counts_swap_exactly_under_reverse_complement` | getting the strand flip wrong |
| `test_reference_context_matches_the_transformed_source` | re-fetches the true reference with `samtools faidx` and checks the rendered context equals `transform(truth)`, and that REF sits at position 0 before *and* after |
| `test_match_mismatch_structure_is_preserved` | a permutation that is not a bijection |
| `test_one_row_per_normalised_candidate` | duplicate candidates from coordinate representation or liftover |
| `test_examples_are_not_genomically_clustered` | an effective sample size smaller than the row count |

---

# Part III — Baselines and the harness check

Three families of baseline, so an LLM number can be read in context:

**Heuristics** — single thresholds a reviewer could apply by eye: `tumor VAF ≥ 0.20`,
`tumor ALT ≥ 20`, `normal ALT == 0`, `tumor ALT base quality ≥ 30`, `tumor ALT MAPQ ≥
55`, ALT strand balance, plus a five-condition "reviewer-style rule".

**Classical ML** — logistic regression, random forest and gradient boosting over the
same structured features, trained on candidates **strictly disjoint** from every
benchmark example (asserted, not assumed) and drawn from the same universe.

**DeepSVR** — the published classifier from
[Ainscough et al. 2018](https://doi.org/10.1038/s41588-018-0257-y), run on its own
shipped weights. `deepsvr/data/model.h5` plus `deep_learning_classifier.json` describe a
plain feed-forward tanh stack with a 3-way softmax, so the forward pass is reimplemented
in numpy and no deep-learning runtime is needed. DeepSVR's per-batch min–max scaling is
a real weakness of the published pipeline — scores depend on what else is in the batch —
but reproducing the historical baseline means reproducing it, so scaling is fit over the
whole 192,241-row table exactly as DeepSVR's own notebook did.

### The harness check

Following exp1's rule — validate against a published number *before* spending API budget
— [`scripts/08_validate_deepsvr_baseline.py`](scripts/08_validate_deepsvr_baseline.py)
reruns DeepSVR's own AML31 analysis over our rebuilt feature table:

```
AML31 candidate table: 192,241 sites, 1,336 platinum
feature matrix: (192241, 59)

DeepSVR somatic score vs platinum membership, all 192,241 sites
  ROC AUC = 0.9657   (DeepSVR published 0.970)
  ROC AUC on the candidate universe (35,223 sites) = 0.9719

OK: within 0.02 of the published figure.
```

This is the load-bearing check of the whole project. Landing within 0.005 of a published
figure validates, simultaneously: the read-count parser, the obfuscation codec, the
coordinate join, the platinum join, the feature naming and ordering, the scaling
procedure, and the numpy forward pass. If it fails, nothing downstream is trustworthy,
and the script exits non-zero.

---

# Part IV — Results

Chance is 0.5 on every set. Full tables with confidence intervals, sensitivity,
specificity, MCC, AUROC, AUPRC, Brier and calibration are in
[`data/results/summary.md`](data/results/summary.md).

Models: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `zai-org/GLM-5.3`, all via
Together AI, temperature 0, no tools, single turn. Two prompt variants, `v1_bare`
(task + evidence glossary + output format) and `v2_sop` (the same plus a condensed form
of the Barnell manual-review SOP), so the SOP effect can be measured the way Barnell
measured it on humans.

## 6.1 Headline numbers

### `main` — 1,000 examples, random balanced sample

| | accuracy | 95% CI | AUROC |
|---|---|---|---|
| logistic regression | 0.985 | 0.978–0.992 | 0.991 |
| random forest | 0.976 | 0.967–0.985 | 0.996 |
| gradient boosting | 0.976 | 0.966–0.985 | 0.996 |
| **gpt-oss-20b** (SOP) | **0.972** | 0.961–0.982 | 0.989 |
| **gpt-oss-120b** (SOP) | **0.948** | 0.934–0.962 | 0.986 |
| reviewer-style rule | 0.944 | 0.930–0.958 | 0.928 |
| *human reviewers, after SOP* | *0.941* | — | — |
| DeepSVR (tuned threshold) | 0.937 | 0.921–0.952 | 0.973 |
| **gpt-oss-120b** (no SOP) | **0.935** | 0.920–0.950 | 0.987 |
| matched-features-only probe | 0.912 | 0.895–0.929 | 0.930 |
| `tumor VAF ≥ 0.20` | 0.911 | 0.894–0.929 | 0.928 |
| *human reviewers, before SOP* | *0.774* | — | — |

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

### `matched_hard` — 502 examples, negatives matched on depth / ALT count / VAF

| | accuracy | 95% CI | sens. | spec. | AUROC |
|---|---|---|---|---|---|
| DeepSVR (tuned threshold) | **0.699** | 0.659–0.737 | 0.940 | 0.458 | **0.791** |
| `tumor ALT MAPQ ≥ 55` | 0.659 | 0.618–0.699 | 0.960 | 0.359 | 0.772 |
| reviewer-style rule | 0.639 | 0.600–0.681 | 0.880 | 0.398 | 0.513 |
| random forest | 0.633 | 0.590–0.675 | 0.972 | 0.295 | 0.750 |
| logistic regression | 0.625 | 0.582–0.669 | 1.000 | 0.251 | 0.677 |
| gradient boosting | 0.606 | 0.562–0.647 | 0.972 | 0.239 | 0.756 |
| **gpt-oss-20b** (SOP) | **0.597** | 0.553–0.639 | 0.976 | 0.216 | 0.574 |
| `tumor ALT base quality ≥ 30` | 0.598 | 0.554–0.639 | 0.988 | 0.207 | 0.652 |
| **gpt-oss-120b** (no SOP) | **0.584** | 0.538–0.627 | 0.896 | 0.271 | 0.570 |
| **gpt-oss-120b** (SOP) | **0.578** | 0.534–0.622 | 0.908 | 0.247 | 0.557 |
| **GLM-5.3** (SOP) | **0.556** | 0.515–0.604 | 0.905 | 0.233 | 0.576 |
| normal ALT == 0 | 0.550 | 0.506–0.594 | 0.924 | 0.175 | 0.550 |
| matched-features-only probe | 0.502 | 0.460–0.546 | 0.813 | 0.191 | 0.538 |
| `tumor VAF ≥ 0.20` | 0.500 | 0.458–0.544 | 0.813 | 0.187 | 0.513 |

Every LLM lands below every classical model and below DeepSVR. Scale and reasoning
effort do not help: GLM-5.3 spends ~2,800 output tokens per call and finishes last of
the three.

## 6.2 What is producing the score

This is the analysis that changes how the `main` numbers should be read. It follows
exp1's first reporting rule: *a score is not a capability claim until you have checked
what produced it.*

On `matched_hard`, where `tumor VAF ≥ 0.20` is exactly 50% accurate by construction:

| | agreement with the VAF rule | accuracy where that rule is wrong (n=250–251) |
|---|---|---|
| gpt-oss-120b (no SOP) | 0.861 | 0.223 (0.171–0.275) |
| gpt-oss-120b (SOP) | 0.886 | 0.191 (0.143–0.239) |
| gpt-oss-20b (SOP) | 0.900 | 0.196 (0.148–0.248) |
| GLM-5.3 (SOP) | **0.929** | **0.132** (0.090–0.175) |

and on `main`, where the same rule is 91.1% accurate:

| | accuracy | agreement with the VAF rule | accuracy where it is wrong (n=89) |
|---|---|---|---|
| gpt-oss-120b (SOP) | 0.948 | 0.919 | 0.663 (0.562–0.753) |
| gpt-oss-20b (SOP) | 0.972 | 0.917 | 0.809 (0.719–0.888) |

Read together: on `main` the models track a one-line threshold nine times out of ten,
and on the tenth they are right about two-thirds of the time. On `matched_hard` they
track the same threshold *just as closely* even though it has been rendered useless, and
where it points the wrong way they follow it — 13–22% correct, well below chance, in the
direction of the cue.

The call distribution says the same thing from another angle. Every model calls 83–88%
of `matched_hard` somatic: sensitivity 0.90–0.98, specificity 0.22–0.27. They are not
weighing artifact evidence against allele fraction. They are mostly reading allele
fraction.

The **SOP prompt** — the intervention worth +16.7 points to human reviewers — moves
gpt-oss-120b by **+1.3 points on `main`** (confidence intervals overlap) and **−0.6
points on `matched_hard`**.

## 6.3 The mechanistic-tag task

The plan's optional secondary task: ask the model to name the artifact patterns behind
its call, using Barnell's tag vocabulary (`v3_tags`). There is no tag ground truth, so
this is diagnostic only — never scored.

Accuracy is unchanged at 0.584 on `matched_hard`. The interesting part is what the tags
say about the failures. On the **186 artifacts the model wrongly called somatic**, it
still reported:

```
MM (multiple mismatches)   85
MN (mononucleotide repeat) 26
D  (strand bias)            9
SE (single-end rescue)      5
```

It names the artifact evidence and then calls the variant real anyway. Whatever is
producing the call is not the reasoning the model reports alongside it.

## 6.4 Run-to-run variability

Three independent sampled repeats (temperature 0.7) of the whole `matched_hard` set,
gpt-oss-120b:

```
per-example disagreement across repeats: 51 / 502  (10.2%)
single-run accuracy:                     0.574 – 0.594  (sd 0.010)
majority-vote accuracy:                  0.578
```

So the resolution floor is about ±1 point, and no difference smaller than that is
reported as real. This follows exp1's third reporting rule: provider non-determinism is
measured, not assumed away.

## 6.5 What signal survives the matching

Worth stating because it qualifies the comparison against the classical baselines. After
matching, the features that still separate the classes are locus-level mapping-quality
statistics, and the separations are small in absolute terms:

| feature | validated (median) | not validated (median) | separation AUC |
|---|---|---|---|
| tumor ALT single-end MAPQ | 36.83 | 35.88 | 0.820 |
| normal REF single-end MAPQ | 36.69 | 36.15 | 0.801 |
| tumor REF single-end MAPQ | 36.87 | 36.31 | 0.791 |
| normal REF mapping quality | 58.62 | 56.70 | 0.788 |
| tumor ALT mapping quality | 59.39 | 57.77 | 0.772 |
| normal REF summed mismatch quality | 2.10 | 3.39 | 0.699 |
| tumor REF summed mismatch quality | 1.89 | 3.03 | 0.688 |
| tumor REF clipped length | 98.13 | 96.78 | 0.676 |
| *tumor VAF (matched)* | *0.454* | *0.449* | *0.513* |
| *tumor depth (matched)* | *319* | *310* | *0.559* |

Full table: [`data/results/matched_hard_feature_separation.csv`](data/results/matched_hard_feature_separation.csv).

Two things follow.

**First, the matched negatives are the right kind of hard.** They are mostly WGS
artifacts in slightly harder-to-map regions — Barnell's `LM` and `HDR` patterns — not
mislabelled real variants.

**Second, the residual signal is distributional.** Telling 57.8 from 59.4 mean mapping
quality requires knowing the population distribution. A trained classifier gets that
from its training set. A zero-shot reader looking at one example gets nothing. So "the
LLM scores below gradient boosting" is *partly* a calibration gap rather than purely a
reasoning failure — and it also means the residual difficulty is partly *locus*-level
("is this position hard to map?") rather than *candidate*-level ("is this candidate an
artifact?").

Neither caveat explains the sub-chance behaviour. Following a cue that has been made
uninformative, all the way down to 13% correct where it points wrong, is a different
kind of failure from being uncalibrated.

---

# Part V — Interpretation

**What this shows.** On a randomly sampled balanced set of real somatic variant
candidates, general-purpose LLMs score at or near published human-reviewer accuracy —
and that score is very largely a coverage shortcut. Remove the shortcut by matching
positives and negatives on depth, ALT count and VAF, and three models spanning 20B
parameters to a frontier reasoning model all collapse to 55.6–59.7% against a 50% floor,
below every classical baseline and below a 2018 neural classifier on the identical
examples. The models keep following the shortcut after it stops working. Being told what
artifacts look like does not help.

**What this does not show.** It does not show that LLMs cannot do variant review. Three
specific gaps:

* The representation is an aggregate. A reviewer looks at reads. A multimodal model
  looking at a pileup image might do considerably better, and that comparison is exactly
  what Barnell's setup was designed for. It needs the BAMs.
* Part of the classical models' advantage on `matched_hard` is population calibration a
  zero-shot reader cannot have (§6.5). Few-shot prompting with labelled examples, or
  supplying population percentiles alongside each statistic, would separate the
  calibration gap from the reasoning gap. Neither was tried.
* The evidence is at ~300×/~120×, not Barnell's 50×/30×. Deeper evidence makes allele
  fractions cleaner, which if anything makes the shortcut *more* available than it was
  to the human reviewers.

**On the human comparison.** Barnell's 77.4% / 94.1% are a reference point, not a
head-to-head: different variants, different sequencing depth, different representation,
different candidate universe. The honest statement is *"Barnell et al. reported ~94%
accuracy for trained reviewers on a related balanced AML31 manual-review task"* — which
is why that phrasing, and not a direct comparison, is what appears in the figure and the
README.

---

# Part VI — Decisions, costs and things that went wrong

**Things that were nearly wrong and were caught:**

* **DeepSVR's features are min–max normalised.** The first pass at the candidate table
  read depths straight out of `aml31/train.pkl` and produced a median tumor depth of
  0.0003. Raw counts had to come from the `.readcounts` files instead.
* **The gold list has duplicate loci.** 3,958 rows, 3,944 unique variants — one row per
  transcript annotation. The first label join silently added 14 rows. Now collapsed
  before merging, with `validate="one_to_one"` on the merge.
* **The identity permutation.** One of 24 nucleotide permutations, composed with no
  reverse complement, leaves an example completely untransformed. Caught while auditing
  the transform metadata; the draw now redraws.
* **Unparseable responses were being scored as negatives.** GLM-5.3 returns nothing
  parseable for 8% of calls. Silently scoring those as `NOT_VALIDATED` would have
  flattered it on a set where negatives dominate the errors. They are now excluded and
  reported as a parse rate.
* **Mixing decoding settings.** The diagnostics script globbed every response file,
  which majority-voted the greedy runs together with the temperature-0.7 repeats. Now
  separated by temperature.
* **An empty stream is not an answer.** Together signals some server-side failures
  inside an otherwise-200 stream, with no finish reason and no usage. Those were
  recorded as successful empty responses and never retried. Now they raise and retry.

**The API budget.** $18.48 total, against ~$15 agreed:

| model | calls | input tokens | output tokens | cost |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 4,510 | 8,145,880 | 2,099,845 | $2.48 |
| `openai/gpt-oss-20b` | 1,251 | 2,422,089 | 1,038,807 | $0.33 |
| `zai-org/GLM-5.3` | 740 | 1,354,530 | 3,130,355 | **$15.67** |
| | | | | **$18.48** |

The two gpt-oss models covered all 1,251 examples, both prompt variants, the repeat runs
and the tag run, for $2.81. GLM-5.3 cost five times that for 802 examples because it
emits ~2,800 output tokens per call — far above the estimate the budget was set on.

The plan had been two frontier models on the two decisive sets. Once GLM-5.3's real cost
became visible, DeepSeek-V4-Pro was dropped. GLM-5.3 was then at 82% coverage on
`matched_hard` with about $2.50 left to finish, and finishing it was the choice made:
stopping there would have left $13 of spend on an unusable partial result. That is an
overrun on a figure that had been agreed, and it is recorded here rather than smoothed
over. `cost.py` recomputes the table from the recorded token counts.

**Things that were cut deliberately:**

* **Down-thinning the read counts to 50×/30×** to match Barnell's depth. Binomially
  thinning the counts is straightforward, but the quality *averages* would still be
  those measured at full depth, so the result would be a representation that is
  internally inconsistent in a way that is hard to reason about. Not worth adding an
  unvalidated transformation to a benchmark whose whole point is provenance.
* **Scoring the artifact tags.** There is no tag ground truth, so they are used to
  explain failures and never as a metric.

---

# Part VII — What is left

**Blocked on controlled access (dbGaP `phs000159`):**

* Read-level text and pileup-image representations — the two the plan wanted most, and
  the ones closest to what a human reviewer actually sees.
* Negative labels derived from raw validation read counts rather than from gold-list
  membership (Supplemental Dataset 2).
* An actual reproduction of the Barnell candidate universe.

**Blocked on people, not compute:**

* A fresh human baseline on *these* examples. Barnell's numbers describe different
  variants; 50–100 of the `matched_hard` examples reviewed by an experienced analyst
  would settle how much of the difficulty is real and how much is an artifact of the
  matching.

**Cheap and worth doing next:**

* **Few-shot prompting** with labelled examples, and/or supplying population percentiles
  alongside each statistic. This is the single cleanest way to separate the calibration
  gap from the reasoning gap identified in §6.5.
* **A candidate-level matched set** that also matches on locus mappability, so the task
  is unambiguously "is this candidate an artifact?" rather than partly "is this position
  hard to map?".
* **More models.** Three is not a survey. The harness takes a `--model` flag and the
  whole sweep over the open-weight models costs under $3.

**Worth writing to the authors for**, independently of the above: the 300-row IGVNav
input BED, the 5,090-row candidate list, the reviewers' IGVNav outputs, the 30×/50× BAMs
or the exact downsampling seed, and Supplemental Dataset 2. None of the work here was
blocked on a reply.

---

# Appendix — rebuilding from scratch

The frozen eval set, its labels and every raw model response are committed, so scores
can be recomputed without re-running anything:

```bash
python score.py --responses data/results/responses_full.jsonl
python summarize.py
python scripts/10_diagnostics.py
python cost.py
```

Rebuilding the benchmark itself needs the raw inputs, which are not committed (they are
large and all publicly downloadable — every one is listed with a URL and sha256 in
[`provenance/sources.tsv`](provenance/sources.tsv)):

```bash
# clone the source repositories
git clone https://github.com/griffithlab/DeepSVR.git      data/raw/repos/DeepSVR
git clone https://github.com/chrisamiller/aml31SuppSite.git data/raw/repos/aml31SuppSite

# AML31 supplementary tables
mkdir -p data/raw/aml31_site && cd data/raw/aml31_site
for f in suppTable_platinumList.tsv suppTable_goldList.tsv suppTable_snvPerformance.tsv; do
  curl -sSLO "https://aml31.genome.wustl.edu/$f"
done && cd -

# GRCh37 primary assembly, for reference context
mkdir -p data/raw/reference && cd data/raw/reference
curl -sSL https://ftp.ensembl.org/pub/grch37/current/fasta/homo_sapiens/dna/Homo_sapiens.GRCh37.dna.primary_assembly.fa.gz \
  | gunzip > GRCh37.primary.fa
samtools faidx GRCh37.primary.fa && cd -

# the pipeline, in order
python scripts/00_extract_deepsvr_history.py     # pull the blobs out of git history
python scripts/01_audit_deepsvr_history.py       # the Milestone 1 audit
python scripts/02_build_candidates.py            # candidates.parquet + labels.parquet
python scripts/03_explore_label_distributions.py # distributions behind the thresholds
python scripts/04_candidate_universe_stats.py    # prefilter sweep + label-noise estimate
python scripts/05_sample_benchmark.py            # the three benchmark sets
python scripts/06_render_examples.py             # anonymised prompts
python scripts/07_inventory_sources.py           # provenance/sources.tsv
python scripts/08_validate_deepsvr_baseline.py   # MUST PASS before spending budget
python scripts/09_run_baselines.py               # heuristics, classical ML, DeepSVR
python -m pytest tests/ -q                       # 29 checks

# the model sweep (needs TOGETHER_API_KEY)
./sweep.sh
```

### File map

```
README.md         the short version: question, answer, tables, caveats
WRITEUP.md        this document
PLAN.md           the original project plan

configs/
  labels.yaml     candidate universe, both label systems, matching tolerances
  benchmark.yaml  set sizes, random seed, rendering parameters

provenance/
  RECONSTRUCTION.md  the Milestone 1 report — what survived and what did not
  sources.tsv        every raw input: URL, size, sha256, date, role
  references.tsv     the papers and resources, and what each one is used for
  environments/repos.tsv  exact commits of every cloned repository

src/variant_review_eval/
  deepsvr_codec.py  the obfuscation codec, with the derivation written out
  readcounts.py     bam-readcount parser
  labels.py         applies configs/labels.yaml  (private side)
  anonymize.py      the per-example transform
  render_text.py    Representation A
  deepsvr_model.py  numpy reimplementation of the published DeepSVR classifier
  scoring.py        metrics + bootstrap CIs + calibration

scripts/00-10     the construction pipeline, in order
tests/            29 checks: codec, anonymisation, leakage, render integrity
prompts.py        three prompt variants
run_eval.py       the model sweep (Together AI, tool use disabled by construction)
score.py          the only place prompts and labels meet
summarize.py      combined table + figure
cost.py           API spend from recorded token counts
sweep.sh          the sweep as it was run
```
