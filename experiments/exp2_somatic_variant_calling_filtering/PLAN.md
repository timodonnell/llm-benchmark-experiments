# LLM Somatic Variant Review Benchmark

## Project goal

Build a benchmark that tests whether frontier LLMs can inspect tumor/normal short-read sequencing evidence for candidate somatic SNVs and predict whether those candidates are supported by independent orthogonal sequencing.

The benchmark should be inspired as closely as practical by the manual somatic-variant review experiment from:

* Barnell et al. 2019, *Standard operating procedure for somatic variant refinement of sequencing data with paired tumor and normal samples*
* https://www.nature.com/articles/s41436-018-0278-z

The immediate goal is **evaluation, not model training**.

The desired end product is a provenance-tracked set of candidate variants for which we have:

1. ordinary-depth discovery sequencing evidence available to the model;
2. independent high-depth validation evidence used only to construct ground-truth labels;
3. text and image representations suitable for evaluating LLMs;
4. strong controls against label leakage and memorization.

---

# 1. Historical benchmark we are trying to reproduce

Barnell et al. used the AML31 primary tumor and matched normal.

Their experiment was approximately:

```text
AML31 primary tumor + matched normal
        │
        ├── downsample discovery data
        │     normal: 30×
        │     tumor:  50×
        │
        ├── align to GRCh38
        │
        ├── MuTect ∪ VarScan
        │       143,042 candidate variants
        │
        ├── intersect with variants having
        │   orthogonal ~1,000× validation sequencing
        │
        │       5,090 candidates
        │
        ├── label according to AML31 platinum list
        │       │
        │       ├── 1,186 positive
        │       └── 3,904 negative
        │
        └── sample
                150 positive
                150 negative

                = 300 manually reviewed variants
```

The 300 variants were reviewed by humans using IGV/IGVNav.

A major objective of this project is to determine whether the **exact 300 variants** used in Barnell can be recovered.

However, reproducing those exact 300 variants is not required for the overall benchmark to succeed.

The scientifically important object is the larger set of candidate somatic variants for which ordinary-depth discovery evidence can be compared with independent validation evidence.

---

# 2. Important ground-truth issue

Do not assume that:

```text
not in AML31 platinum list == definitely false variant
```

The original AML31 project deliberately created a very high-confidence "platinum" list.

It also identified an additional "gold" set of variants that may be genuine but did not meet the stringent platinum criteria.

Relevant AML31 resources:

* https://aml31.genome.wustl.edu/
* https://aml31.genome.wustl.edu/methods.html
* https://aml31.genome.wustl.edu/analyses.html

Therefore construct **two label systems**.

### Historical Barnell labels

Use exactly the definition required to reproduce Barnell:

```text
positive = candidate is in AML31 platinum list
negative = candidate is not in AML31 platinum list
```

Call this:

```text
barnell_historical
```

This allows direct comparison with the historical experiment.

### Strict validation labels

Construct a second, scientifically cleaner label set using the orthogonal validation sequencing itself.

Conceptually:

```text
POSITIVE

high-quality orthogonal evidence supports
the somatic alternate allele


NEGATIVE

adequate orthogonal sequencing coverage
AND strong evidence against the somatic allele
AND not platinum
AND not gold


EXCLUDE / AMBIGUOUS

gold but not platinum
OR inadequate validation coverage
OR conflicting/ambiguous validation evidence
```

Call this:

```text
strict_validation
```

Do not let historical convenience determine the primary biological truth definition.

---

# 3. Execution strategy

Implement this project in explicit milestones.

**Do not begin by downloading hundreds of GB of raw sequencing data.**

First determine what historical files and intermediate artifacts already survive publicly.

The initial deliverable should be a reconstruction report.

---

# Milestone 1 — Repository archaeology

## Goal

Determine whether any of the following historical objects can be recovered directly:

1. the exact Barnell 300;
2. the complete 5,090 validation-overlapping candidates;
3. the complete 143,042 discovery candidates;
4. the historical 30× normal / 50× tumor discovery BAMs;
5. the manual-review output files from the four reviewers;
6. useful intermediate read-count or feature tables.

Do not perform major sequencing downloads during this milestone.

---

## 3.1 Clone relevant repositories with full history

At minimum inspect:

```bash
git clone https://github.com/griffithlab/DeepSVR.git
git clone https://github.com/griffithlab/igvnav.git
```

Also identify any relevant AML31 or Griffith Lab repositories.

Do **not** shallow clone.

For every repository:

```bash
git log --all --oneline --decorate
git log --all --name-only --format='' | sort -u
```

---

## 3.2 Inspect historical DeepSVR data

The current repository had substantial data removed during cleanup.

Inspect the repository state before that cleanup, including commit:

```text
8fe4f0acdc82657df0086ad95d510bbd8d3aa586
```

Check out that revision in a separate worktree or branch.

Example:

```bash
git worktree add ../DeepSVR-old 8fe4f0acdc82657df0086ad95d510bbd8d3aa586
```

Historically relevant files include:

```text
data/aml31/AML31/readcounts.zip
data/aml31/AML31/train.pkl
data/training_data.pkl
data/training_data_human_readable.pkl
data/false_positives_to_review.tsv
data/false_positives_to_review.reviewed.txt
data/false_positives_to_review_f.tsv
data/false_positives_to_review_f.reviewed.txt
data/manual_rereview/
data/reviewer_comparison/
data/sites_per_sample
notebooks/AML31 validation analysis.ipynb
notebooks/Manual reviewer agreement analysis.ipynb
```

Inspect every relevant pickle, TSV, text file, ZIP archive, and notebook.

---

## 3.3 Characterize the historical AML31 DeepSVR rows

The historical DeepSVR repository appears to contain approximately:

```text
835 sites for H_KA-452198
```

Determine exactly what those 835 sites represent.

For example:

```python
import pandas as pd

df = pd.read_pickle("data/training_data.pkl")

mask = df.index.astype(str).str.contains("H_KA-452198")
aml31 = df.loc[mask]

print(df.shape)
print(aml31.shape)
print(aml31.index[:20])

for col in aml31.columns:
    print(col)
```

Report:

* exact number of AML31 rows;
* genomic coordinates;
* labels;
* feature columns;
* relationship to the Barnell experiment;
* whether these sites overlap the 5,090 candidates;
* whether these sites include any or all of the manually reviewed 300.

Do **not** assume that a DeepSVR AML31 subset is the Barnell 300.

---

## 3.4 Inspect `readcounts.zip`

Extract and characterize:

```bash
unzip -l data/aml31/AML31/readcounts.zip
unzip data/aml31/AML31/readcounts.zip -d /tmp/aml31_readcounts
```

Determine:

* filenames;
* number of variants represented;
* coordinate system;
* genome build;
* tumor/normal samples represented;
* fields contained;
* relationship to the 192k AML31 validation table;
* relationship to the 143,042 Barnell discovery candidates;
* relationship to the 5,090 validation-overlapping candidates;
* relationship to the 300 manually reviewed candidates.

Document conclusions explicitly.

---

## 3.5 Search full Git history for candidate manifests

Search by filename and content.

Examples:

```bash
git log --all --name-only --format='' \
    | sort -u \
    | grep -Ei 'aml31|review|platinum|validation|variant|bed|igv'
```

Search historical commits for known counts and identifiers:

```bash
git log --all -S'H_KA-452198' --oneline
git log --all -S'143042' --oneline
git log --all -S'5090' --oneline
git log --all -S'1186' --oneline
git log --all -S'3904' --oneline
```

Search deleted branches and tags as well.

Look especially for:

```text
*.bed
*.tsv
*.txt
*.pkl
*.pickle
*.csv
*.vcf
```

containing approximately:

```text
300
400
5,090
143,042
```

candidate records.

---

## 3.6 Search IGVNav history

The historical manual reviewers used IGVNav.

Search the repository and all historical commits for:

```text
AML31
H_KA-452198
platinum
review
validation
```

IGVNav candidate files are particularly valuable because they are likely to contain fields such as:

```text
chromosome
start
stop
ref
var
call
tags
notes
```

A 300-row IGVNav input or output file may identify the exact benchmark directly.

---

## 3.7 Inspect GitHub forks and related repositories

Search:

* forks of DeepSVR;
* forks of IGVNav;
* Griffith Lab repositories;
* repositories owned by paper authors;
* repositories that reference AML31 or H_KA-452198.

Search filenames and strings such as:

```text
AML31
H_KA-452198
AML31*.bed
*review*.bed
*review*.tsv
IGVNav
platinum
5090
143042
```

Record every relevant result in the reconstruction report.

---

## 3.8 Define the standard for claiming the exact Barnell 300

Do **not** call a 300-variant set the "Barnell 300" merely because it contains 300 variants.

Require strong evidence.

Ideally all of the following should hold:

```text
exactly 300 unique variants

150 platinum-positive
150 non-platinum

provenance ties the file to the Barnell
manual-review experiment

and/or

reviewer output files correspond to these coordinates
```

If these requirements cannot be met, name a reconstructed sample:

```text
Barnell-derived-300
```

rather than:

```text
Barnell-300
```

---

# 4. Milestone 1 deliverable

Produce:

```text
provenance/RECONSTRUCTION.md
```

It must answer:

```text
Did we recover the exact Barnell 300?

Did we recover the full 5,090 candidates?

Did we recover the 143,042 discovery candidate manifest?

Did we recover the discovery BAMs?

What exactly are the 835 AML31 DeepSVR rows?

What exactly is contained in readcounts.zip?

Which files existed historically but are no longer public?

What data must still be reconstructed?
```

Include exact file paths, commits, checksums where appropriate, and evidence supporting each conclusion.

Stop after this milestone and make the state of the reconstruction clear before undertaking large data-processing jobs.

---

# 5. Parallel action — contact authors

Independently of the computational reconstruction, prepare a concise request to the original authors for:

1. the 300-row IGVNav input BED used in the manual-review experiment;
2. the complete 5,090-row candidate list;
3. the four reviewers' IGVNav output files, if available;
4. the exact discovery BAMs used for the 30×/50× experiment;
5. otherwise, the exact downsampling procedure and random seed.

Do not make progress on the project contingent on obtaining these files.

---

# Milestone 2 — Reconstruct validation truth

## Goal

Create a canonical table representing candidates and independent orthogonal validation evidence.

---

# 6. AML31 controlled-access data

The AML31 project contains large supplementary datasets available through dbGaP:

```text
phs000159
```

Important historical resources include approximately:

```text
Dataset S1
371,976 calls produced by seven WGS callers

Dataset S2
198,814 sites selected for deep validation
```

Dataset S2 is especially important because it contains orthogonal validation read counts.

Known AML31 WGS runs include:

```text
SRR2470200
primary tumor

SRR2177258
matched normal
```

Verify every accession and sample mapping before use.

Do not expose validation reads or validation-derived measurements to the evaluated LLM.

---

# 7. Data provenance manifest

Create:

```text
provenance/sources.tsv
```

Suggested schema:

```text
logical_name
accession
filename
source_url
source_database
sample_id
sample_role
sequencing_type
genome_build
expected_size
sha256
date_downloaded
notes
```

Every downstream artifact must be traceable to its source.

---

# 8. Obtain AML31 platinum and gold lists

Acquire and normalize:

```text
platinum variants
gold variants
```

Determine:

* original genome build;
* coordinate convention;
* REF/ALT representation;
* whether indels require normalization;
* whether multiallelic records occur.

Do not compare variants by raw strings before normalization.

---

# 9. Build orthogonal validation table

Construct:

```text
data/processed/validation_sites.parquet
```

Suggested fields:

```text
variant_uid

chrom_source
pos_source
ref_source
alt_source
source_build

chrom_grch38
pos_grch38
ref
alt

in_platinum
in_gold

validation_tumor_depth
validation_tumor_ref_count
validation_tumor_alt_count
validation_tumor_other_count
validation_tumor_vaf

validation_normal_depth
validation_normal_ref_count
validation_normal_alt_count
validation_normal_other_count
validation_normal_vaf

liftover_status
normalization_status
notes
```

Create a stable internal:

```text
variant_uid
```

that does not depend on future anonymization.

---

# 10. Quantify disagreement between Barnell labels and AML31 gold set

This is an important analysis.

For the historical Barnell candidate universe, calculate:

```text
number of Barnell-negative variants that are in AML31 gold
```

and report:

```text
N Barnell negatives
N also in gold
fraction also in gold
```

This quantifies how noisy the original:

```text
non-platinum == false positive
```

definition may be.

---

# 11. Define strict validation labels

Write the labeling logic in:

```text
configs/labels.yaml
```

Do not hard-code thresholds only inside Python.

Initial logic should be conservative.

For example:

```yaml
strict_positive:
  min_validation_tumor_depth: TBD
  min_validation_tumor_alt_count: TBD
  min_validation_tumor_vaf: TBD
  max_validation_normal_alt_count: TBD
  exclude_gold_only: false

strict_negative:
  min_validation_tumor_depth: TBD
  min_validation_normal_depth: TBD
  max_validation_tumor_alt_count: TBD
  exclude_platinum: true
  exclude_gold: true
```

Do not choose final thresholds arbitrarily.

Inspect the empirical validation-read distributions first.

Generate plots/tables showing:

```text
tumor validation depth
normal validation depth
tumor ALT count
normal ALT count
tumor VAF
normal VAF
```

for platinum, gold, and other sites.

Then choose conservative thresholds and document the rationale.

---

# Milestone 3 — Reconstruct the Barnell candidate universe

## Goal

Recover or reproduce:

```text
143,042 discovery calls
→
5,090 candidates with orthogonal validation
```

---

# 12. Prefer recovering historical manifests to rerunning callers

Search first for the original:

```text
143,042 candidate manifest
```

or:

```text
5,090 candidate manifest
```

If either survives, prefer it over recreating the exact call set.

This avoids uncertainty from:

* stochastic downsampling;
* software-version differences;
* reference differences;
* alignment differences;
* caller implementation differences.

---

# 13. Historical calling workflow

If the original manifest cannot be recovered, reproduce the Barnell protocol as closely as practical.

The intended workflow is:

```text
raw AML31 tumor/normal data
        ↓
downsample
        ↓
normal ~30×
tumor  ~50×
        ↓
align to GRCh38
        ↓
MuTect
VarScan
        ↓
union calls
        ↓
143,042 candidate target
```

Use historical software versions whenever possible.

Important:

```text
MuTect != Mutect2
```

Do not silently substitute modern GATK Mutect2 if the objective is historical reproduction.

Similarly avoid silently replacing the original workflow with:

```text
BWA-MEM2
modern GATK preprocessing
modern caller defaults
```

unless exact historical reproduction proves impossible.

---

# 14. Pin the historical environment

Create a reproducible environment using Docker or Apptainer.

Record exact versions of:

```text
reference genome
BWA
SAMtools
Picard
MuTect
VarScan
Java
Python
workflow code
```

Where historical versions are uncertain, document that explicitly.

---

# 15. Downsampling

The historical paper gives target coverage but may not provide the random seed.

If exact BAMs or seeds cannot be recovered, reproducibility will be approximate.

A different read subset may produce:

```text
143,xxx candidates
```

rather than exactly:

```text
143,042
```

If this occurs, do not force the count artificially.

Name the result:

```text
Barnell-protocol reproduction
```

rather than an exact Barnell reconstruction.

Record:

```text
downsampling method
seed
input read count
output read count
achieved coverage
```

---

# 16. Candidate intersection

After reconstructing discovery calls:

```text
MuTect calls
∪
VarScan calls
```

normalize variants and intersect against sites with independent orthogonal validation.

The expected historical counts are:

```text
discovery candidates:        143,042
validated overlap:             5,090
platinum among overlap:        1,186
non-platinum among overlap:    3,904
```

If reproducing the exact historical pipeline, enforce these as assertions.

Example:

```python
assert len(discovery_union) == 143_042
assert len(validated_overlap) == 5_090
assert validated_overlap["in_platinum"].sum() == 1_186
assert (~validated_overlap["in_platinum"]).sum() == 3_904
```

If an assertion fails:

1. stop;
2. generate diagnostics;
3. identify the discrepancy;
4. do not silently continue as though exact reconstruction succeeded.

---

# 17. Variant normalization and coordinate integrity

Normalize all variants before joins.

Use tools such as:

```text
bcftools norm
```

as appropriate.

For every normalized SNV:

```python
assert reference_base == ref
```

Track liftover separately.

Do not overwrite original coordinates.

Maintain:

```text
source coordinates
normalized source coordinates
GRCh38 coordinates
```

and transformation status.

---

# Milestone 4 — Canonical candidate dataset

Create:

```text
data/processed/candidates.parquet
```

Suggested schema:

```text
variant_uid

chrom_grch38
pos_grch38
ref
alt

source_chrom
source_pos
source_ref
source_alt
source_build

in_barnell_discovery_union
has_orthogonal_validation

in_platinum
in_gold

barnell_label
strict_label

validation_normal_depth
validation_tumor_depth

validation_normal_ref_count
validation_normal_alt_count
validation_normal_other_count

validation_tumor_ref_count
validation_tumor_alt_count
validation_tumor_other_count

validation_normal_vaf
validation_tumor_vaf

discovery_normal_depth
discovery_tumor_depth

discovery_normal_ref_count
discovery_normal_alt_count
discovery_normal_other_count

discovery_tumor_ref_count
discovery_tumor_alt_count
discovery_tumor_other_count

discovery_normal_vaf
discovery_tumor_vaf

liftover_status
normalization_status

source_dataset
notes
```

Validation-derived fields must later be separated from anything available to the evaluated model.

---

# Milestone 5 — Extract discovery evidence

## Core principle

The model sees:

```text
ordinary-depth discovery sequencing evidence
```

The model must **never** see:

```text
orthogonal validation sequencing evidence
```

Validation evidence is ground truth only.

---

# 18. Enforce data separation architecturally

Use separate locations such as:

```text
data/
├── discovery/
│   ├── tumor.bam
│   └── normal.bam
│
├── validation_private/
│   └── labels.parquet
│
└── benchmark_public/
```

Benchmark-rendering code may access:

```text
candidate coordinates
discovery BAMs
```

but should not need access to validation sequencing data.

Implement automated leakage tests.

---

# 19. Extract discovery evidence around each candidate

Start with approximately:

```text
±100 bp reference context
```

and all reads overlapping the candidate.

Extract both:

```text
tumor
normal
```

Preserve useful sequencing properties:

```text
sequence
base quality
mapping quality
strand
CIGAR
pairing status
mate relationship
insert size
duplicate flag
soft clipping
supplementary status
secondary status
```

Do not expose absolute genomic identity in the benchmark representation.

---

# Milestone 6 — Benchmark representations

Generate three representations of each variant.

---

# 20. Representation A — Structured summary

Example:

```text
Candidate:
REF: C
ALT: T

TUMOR
depth: 52
ref reads: 39
alt reads: 11
other reads: 2
alt VAF: 0.212

alt reads on + strand: 5
alt reads on - strand: 6

mean alt base quality: 34.2
mean alt mapping quality: 56.8


NORMAL
depth: 31
ref reads: 31
alt reads: 0
other reads: 0
alt VAF: 0.000
```

Add other useful aggregate features where appropriate.

Purpose:

> Test whether the model understands variant-review logic when parsing individual reads is not required.

---

# 21. Representation B — Anonymized read-level text

This should be the primary text benchmark.

Example format:

```text
CANDIDATE

position: 0
ref: C
alt: T


REFERENCE

positions -100 to +100:

ACGT...


TUMOR READS

read_001
strand: +
start: -63
mapq: 60
cigar: 101M
sequence: ...
qualities: ...

read_002
strand: -
start: -42
mapq: 57
cigar: 79M22S
sequence: ...
qualities: ...


NORMAL READS

...
```

Use relative coordinates.

Strip:

```text
original read name
chromosome
absolute coordinate
sample name
read-group identifiers
sequencing-center identifiers
filenames
accessions
```

Preserve information necessary for artifact detection.

---

# 22. Representation C — Standardized pileup image

Render a tumor/normal pileup image similar to IGV.

Standardize:

```text
candidate centered
same width
same genomic scale
tumor and normal consistently ordered
reference sequence visible
coverage visible
base mismatches visible
strand distinguishable
soft clipping visible where possible
```

Do not display:

```text
gene names
chromosome
absolute coordinates
known variant annotations
clinical annotations
```

Purpose:

> Evaluate multimodal models on a task close to the historical human-review workflow.

---

# Milestone 7 — Anti-contamination transformations

Models may have memorized AML31 variants or genomic sequences.

Strongly anonymize benchmark examples.

---

# 23. Remove coordinate identity

Do not expose:

```text
chromosome
absolute position
gene
transcript
protein consequence
dbSNP ID
COSMIC ID
sample accession
AML31
```

Represent the candidate position as:

```text
0
```

and all other positions relative to it.

---

# 24. Per-example nucleotide permutation

Implement an optional but recommended transformation.

For every example, choose a random one-to-one mapping such as:

```text
A → G
C → A
G → T
T → C
```

Apply it consistently to:

```text
reference sequence
read sequences
REF allele
ALT allele
```

This preserves:

```text
match/mismatch structure
homopolymers
dinucleotide repeats
tandem repeats
variant allele fraction
read orientation
base qualities
mapping qualities
alignment structure
```

while making memorization of known genomic loci substantially harder.

Store the secret mapping outside the benchmark prompt.

---

# 25. Random reverse complementation

Randomly reverse-complement approximately half of examples.

Apply consistently to:

```text
reference
reads
REF
ALT
strands
relative coordinates
```

Maintain transformation metadata privately.

---

# 26. Transformation metadata

Store:

```text
variant_uid
base_permutation
reverse_complemented
coordinate_offset
render_version
```

outside the benchmark prompt.

Implement tests confirming that transformations preserve the relevant evidence topology.

---

# Milestone 8 — Benchmark sampling

Construct at least two benchmark sets.

---

# 27. Historical-comparison set

If the exact Barnell 300 is recovered:

```text
use the exact 300
```

Otherwise construct:

```text
150 historical positives
150 historical negatives
```

using a deterministic random seed.

For example:

```python
RANDOM_SEED = 20260904
```

Name it:

```text
Barnell-derived-300
```

---

# 28. Larger benchmark

Aim initially for:

```text
500 strict positives
500 strict negatives
```

if enough high-confidence variants survive.

Final size can be changed after examining the candidate distribution.

---

# 29. Matched-hard subset

Do not allow the benchmark to be solved only using VAF or read depth.

Construct a difficult subset in which positives and negatives are approximately matched on:

```text
tumor depth
normal depth
tumor ALT count
tumor VAF
possibly base quality
possibly mapping quality
```

For example, if historical negatives mainly have:

```text
VAF ~2%
```

and positives mainly have:

```text
VAF ~30%
```

then the task is too easy.

The matched-hard subset should force models to examine read-level artifact patterns.

---

# Milestone 9 — Benchmark task

The primary task should be objective and machine-gradable.

---

# 30. Primary output format

Use a strict response such as:

```json
{
  "call": "VALIDATED_SOMATIC",
  "confidence": 87
}
```

or:

```json
{
  "call": "NOT_VALIDATED",
  "confidence": 93
}
```

Allowed calls:

```text
VALIDATED_SOMATIC
NOT_VALIDATED
```

Confidence:

```text
0–100
```

---

# 31. Primary metrics

Report:

```text
accuracy
balanced accuracy
sensitivity
specificity
Matthews correlation coefficient
AUROC
AUPRC
Brier score
calibration
```

Use bootstrap confidence intervals over variants.

Because benchmark sets should be balanced, accuracy should remain easy to interpret.

---

# 32. Run-to-run variability

Frontier models may be stochastic.

For each model/example combination, ideally run:

```text
3–5 independent repetitions
```

Report:

```text
mean accuracy
standard deviation
per-example disagreement rate
majority-vote accuracy
confidence calibration
```

Keep model settings documented.

---

# 33. Secondary mechanistic reasoning task

After the binary benchmark is working, optionally ask models to identify likely artifact mechanisms.

Example:

```json
{
  "call": "NOT_VALIDATED",
  "confidence": 93,
  "artifact_tags": ["SSE", "E"],
  "rationale": "..."
}
```

Potential Barnell-style tags include:

```text
D    directional / strand bias
NCN  no-count normal
LCN  low-count normal
LCT  low-count tumor
MV   multiple variants
LVF  low variant frequency
MM   multiple mismatches
HDR  high-discrepancy region
LM   low mapping quality
TN   tumor in normal
SI   short insert
SIO  short insert only
AI   adjacent indel
SSE  same start/end
E    end of reads
MN   mononucleotide repeat
DN   dinucleotide repeat
TR   tandem repeat
AO   ambiguous other
```

Do **not** make free-text rationale scoring the primary benchmark.

The orthogonal validation outcome should remain the principal objective target.

---

# Milestone 10 — Baselines

Run several baseline classes.

---

# 34. Simple heuristic baselines

Examples:

```text
tumor ALT count >= N
tumor VAF >= threshold
normal ALT count == 0
```

Add progressively more realistic rules involving:

```text
strand balance
MAPQ
base quality
read-end position
soft clipping
```

These determine how much performance comes from trivial statistics.

---

# 35. Classical machine-learning baseline

Train/evaluate models such as:

```text
logistic regression
random forest
gradient-boosted trees
```

using structured summary features.

Use strict train/test separation.

Do not train on examples included in the evaluation set.

---

# 36. DeepSVR baseline

Attempt to reproduce/evaluate the historical DeepSVR classifier.

Important questions:

```text
Was AML31 excluded from its training set?

Can the original model be reproduced?

Are pretrained weights available?

Which feature representation does it expect?
```

Use DeepSVR as a historical machine-learning comparator if technically feasible.

---

# 37. Frontier LLM baselines

Evaluate current frontier models under identical conditions.

No tools.

No web.

No external annotation databases.

Use exactly the evidence provided in each example.

Compare:

```text
structured summary
read-level text
pileup image
```

where model capabilities allow.

---

# Milestone 11 — Human comparison

There are two possible forms of human comparison.

---

# 38. Historical human comparison

If the exact Barnell 300 and equivalent discovery evidence are recovered, compare model performance directly with Barnell's reported human reviewer performance.

If the exact historical benchmark is not recovered, phrase comparisons carefully.

For example:

```text
Barnell et al. reported approximately X performance
on a related balanced AML31 manual-review task.
```

Do not imply an exact head-to-head comparison.

---

# 39. New human baseline

Preferably ask one or more experienced somatic variant reviewers to evaluate approximately:

```text
50–100 benchmark examples
```

using the same pileup evidence supplied to multimodal models.

This gives a direct human benchmark for the newly constructed dataset.

---

# Milestone 12 — Leakage and correctness tests

These tests are mandatory.

---

# 40. No validation leakage

Serialized model inputs must not contain:

```text
platinum
gold
validated
validation
validation_depth
validation_vaf
label
```

when those terms derive from ground-truth metadata.

Scan every generated prompt programmatically.

---

# 41. No genomic identity leakage

Prompts must not contain:

```text
AML31
H_KA
SRR2470200
SRR2177258
original chromosome
original genomic position
gene names
transcript IDs
COSMIC IDs
dbSNP IDs
```

unless explicitly running a non-anonymized ablation.

---

# 42. Coordinate integrity

Before transformation:

```python
assert reference[pos] == ref
```

After transformation:

```python
assert transformed_reference[candidate_pos] == transformed_ref
```

---

# 43. Read-transformation integrity

The anonymization procedure must preserve:

```text
which reads support REF
which reads support ALT
which positions mismatch
CIGAR topology
read-start/end relationships
strand relationships
base qualities
mapping qualities
```

Write automated unit tests.

---

# 44. Candidate uniqueness

Ensure:

```text
one row per normalized candidate allele
```

No duplicates due to:

```text
different coordinate representations
multiallelic splitting
liftover duplicates
left-normalization differences
```

---

# 45. Historical count assertions

If claiming exact Barnell reconstruction:

```python
assert len(discovery_union) == 143_042
assert len(validation_overlap) == 5_090
assert validation_overlap.in_platinum.sum() == 1_186
assert (~validation_overlap.in_platinum).sum() == 3_904
```

Failure of these checks means the reconstruction is not exact.

---

# 46. Recommended repository structure

```text
variant-review-eval/
│
├── README.md
├── PLAN.md
├── pyproject.toml
│
├── configs/
│   ├── paths.yaml
│   ├── labels.yaml
│   ├── benchmark.yaml
│   └── rendering.yaml
│
├── provenance/
│   ├── RECONSTRUCTION.md
│   ├── sources.tsv
│   ├── references.tsv
│   └── environments/
│
├── scripts/
│   ├── 00_audit_deepsvr_history.py
│   ├── 01_audit_igvnav_history.py
│   ├── 02_inventory_sources.py
│   ├── 03_build_validation_sites.py
│   ├── 04_build_platinum_gold_sets.py
│   ├── 05_build_discovery_calls.py
│   ├── 06_intersect_candidates.py
│   ├── 07_build_strict_labels.py
│   ├── 08_extract_discovery_evidence.py
│   ├── 09_anonymize_evidence.py
│   ├── 10_render_text_examples.py
│   ├── 11_render_pileup_images.py
│   ├── 12_sample_benchmark.py
│   ├── 13_validate_benchmark.py
│   └── 14_score_results.py
│
├── src/
│   └── variant_review_eval/
│       ├── coordinates.py
│       ├── variants.py
│       ├── validation.py
│       ├── evidence.py
│       ├── anonymize.py
│       ├── render_text.py
│       ├── render_image.py
│       ├── sampling.py
│       └── scoring.py
│
├── data/
│   ├── raw/
│   ├── discovery/
│   ├── validation_private/
│   ├── intermediate/
│   └── processed/
│       ├── validation_sites.parquet
│       ├── candidates.parquet
│       ├── benchmark.jsonl
│       └── labels_private.parquet
│
└── tests/
    ├── test_coordinates.py
    ├── test_variant_normalization.py
    ├── test_labels.py
    ├── test_anonymization.py
    ├── test_read_integrity.py
    └── test_no_validation_leakage.py
```

Large controlled-access or sequencing files should be gitignored.

---

# 47. Recommended execution order

Work in this order.

## Phase A

Repository archaeology only.

Deliver:

```text
provenance/RECONSTRUCTION.md
```

Answer the outstanding historical questions before doing expensive computation.

---

## Phase B

Acquire and normalize:

```text
platinum
gold
orthogonal validation data
```

Build:

```text
validation_sites.parquet
```

Quantify:

```text
Barnell negatives ∩ AML31 gold
```

---

## Phase C

Recover or reproduce the Barnell discovery candidate universe.

Build:

```text
candidates.parquet
```

Verify historical counts where applicable.

---

## Phase D

Prototype evidence extraction for only:

```text
~20 variants
```

Generate:

```text
structured summaries
read-level text
pileup images
```

Manually inspect them for correctness.

Do not generate the full benchmark until these examples look good.

---

## Phase E

Construct a pilot benchmark:

```text
50 positive
50 negative
```

Run:

```text
simple heuristic
one classical baseline
one strong frontier LLM
```

The goal is to determine task difficulty.

Possible outcomes:

```text
near chance
→ representation/task may be too difficult

~60–85%
→ promising benchmark regime

>95%
→ likely too easy; construct matched-hard examples
```

---

## Phase F

Construct the full benchmark.

Aim for:

```text
~1,000 examples
```

if data permit.

Include:

```text
balanced overall set
matched-hard subset
historical-comparison subset
```

---

## Phase G

Run full model evaluation and human comparison.

Generate final benchmark metrics and analysis.

---

# 48. Agent operating principles

While implementing this project:

### Prefer provenance over convenience

Every generated table should be traceable to its input files and code.

### Never silently approximate historical methodology

If exact reconstruction is impossible, say so explicitly and name the result accordingly.

### Never expose validation data to models

The central experimental principle is:

```text
discovery evidence → model prediction

independent validation evidence → hidden ground truth
```

### Start small

Prototype on 20 examples before running large-scale BAM processing.

### Preserve raw information

Do not discard original coordinates, labels, or transformation metadata.

### Make transformations reversible

Anonymization should be deterministic given private transformation metadata.

### Use assertions aggressively

Counts, reference alleles, labels, and transformations should fail loudly when inconsistent.

### Document unresolved uncertainty

Do not fill historical gaps with assumptions without recording them.

---

# 49. Definition of project success

A successful first version does **not** require recovery of the exact Barnell 300.

The project succeeds if we can construct a dataset where:

1. candidate variants originate from ordinary-depth tumor/normal sequencing;
2. each candidate has independent orthogonal validation;
3. validation labels are never exposed to the model;
4. model inputs contain enough raw sequencing evidence to perform meaningful variant review;
5. genomic identity is strongly anonymized;
6. objective binary performance can be measured;
7. simple statistical baselines are available;
8. the benchmark contains examples difficult enough that read-level reasoning adds value.

Recovery of the exact Barnell 300 would additionally enable a strong historical human comparison and should therefore be pursued, but it is a secondary requirement rather than the sole purpose of the project.

