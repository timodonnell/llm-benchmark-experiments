# Milestone 1 — reconstruction report

What survives publicly of the Barnell 2019 manual-review experiment and of the AML31
project it was built on, what does not, and what that leaves us able to build.

Every claim below is reproduced by a script in `scripts/`; every input file is listed
with its checksum in [`sources.tsv`](sources.tsv), and every cloned repository with its
exact commit in [`environments/repos.tsv`](environments/repos.tsv).

---

## Summary

| question | answer |
|---|---|
| Did we recover the exact Barnell 300? | **No.** They are not public and no surviving artefact identifies them. |
| Did we recover the 5,090 validation-overlapping candidates? | **No.** |
| Did we recover the 143,042 discovery candidate manifest? | **No.** |
| Did we recover the 30×/50× GRCh38 discovery BAMs? | **No.** Controlled access (dbGaP `phs000159`); the downsampled derivatives were never deposited. |
| What are the ~835 AML31 DeepSVR rows? | 832 deduplicated rows, **816 of them indels**, reviewed by **one** reviewer, 786 called `fail`. **Not** the Barnell 300. |
| What is in `readcounts.zip`? | `bam-readcount` output for the AML31 **discovery WGS** (median depth 303× tumor / 119× normal) at 192,241 sites, plus the site list. |
| Which historical files are gone? | The Barnell candidate manifests, the reviewers' IGVNav files, and AML31 Supplemental Datasets 1 and 2. |
| What must still be reconstructed? | The Barnell candidate universe (needs the BAMs) and any read-level or image representation (also needs the BAMs). |

**Net position.** The historical *experiment* cannot be reproduced. The historical
*ingredients* — a real tumor/normal candidate set, real discovery-depth sequencing
evidence, and labels derived from independent ~1,500× orthogonal capture — all
survive, and are enough to build the benchmark the plan actually asks for.

---

## 1. What was searched

| repository | commit | result |
|---|---|---|
| `griffithlab/DeepSVR` | see `environments/repos.tsv` | **rich.** Data directory emptied by a run of `Clean up repo` commits, but every blob is still reachable in the pack. |
| `griffithlab/igvnav` | see `environments/repos.tsv` | **nothing.** 26 commits, all application code plus a bundled macOS build. The only data file is `test/sample.bed`, 44 rows, unrelated to AML31. |
| `chrisamiller/aml31SuppSite` | see `environments/repos.tsv` | **useful.** The AML31 supplementary website, including the capture design BED. |

The commit named in the plan, `8fe4f0acdc82657df0086ad95d510bbd8d3aa586`, does not
exist in the public DeepSVR repository — it was removed by the history rewrite (the
log contains a run of commits titled `revert to clean out files with bfg`). It is not
needed: the blobs it referenced are reachable from `b7df711` and `a6c5f9c`, and
`scripts/00_extract_deepsvr_history.py` pins each one by blob sha.

Barnell 2019's own supplementary material was checked directly: PMC6450397 carries two
files, a one-page table of inter-reviewer correlation scores and a figure supplement.
Neither contains a variant list. The paper's only data pointers are to
`github.com/genome/cancer-genomics-workflow` (the workflow, not the data) and
`github.com/griffithlab/igvnav` (the tool, not the reviews).

## 2. The obfuscation key

Three of the recovered DeepSVR files ship with their row identifiers obfuscated —
`training_data.pkl`, `aml31/train.pkl` and the platinum TSV all use ids like
`dDkLRGE= BER9RmBHYnALDWMcYEhIaQdGf0URSRU=` where DeepSVR's own `PrepareData` builds
`H_KA-452198~10:105734402-105734402C>-`.

The encoding is base64 over a repeating-key XOR with the 16-byte key
`5tGwPwRB95Q1QxxY`. It was recovered by aligning the obfuscated platinum TSV against
`Supplemental_Dataset_3-PlatinumSnvList_annotate.txt`, which carries the same 1,343
rows in the same order with plaintext coordinates.

It is verified, not assumed: DeepSVR also shipped
`data/DeepSVR_Classifier/training_data_features.pkl`, the *same 41,832 rows* with a
plaintext index. Decoding the obfuscated index reproduces it exactly, row for row
(`tests/test_deepsvr_codec.py`). Without this step none of the recovered readcount
tables can be joined to anything.

This is not a security matter. The obfuscation is cosmetic and the coordinates it
hides are published in plaintext on the AML31 supplementary site; decoding only makes
the tables usable.

## 3. The ~835 AML31 rows are not the Barnell 300

`data/sites_per_sample` records `H_KA-452198  835`. The deduplicated table holds 832.
Decoded (`scripts/01_audit_deepsvr_history.py`):

```
rows                     832
  SNVs                    16
  indels                 816
manual-review calls      f 786   g 22   a 15   s 9
reviewers                reviewer_2 only  (832 / 832)
in the platinum list       5
```

Barnell's 300 were **SNVs**, **balanced 150 platinum / 150 non-platinum**, and reviewed
by **four** reviewers. This set is indel-dominated, 94% `fail`, single-reviewer, and
almost disjoint from the platinum list. It belongs to DeepSVR's training corpus, not to
the Barnell experiment. Under the plan's evidence standard it is not the Barnell 300
and is not a candidate for one.

## 4. What `readcounts.zip` actually contains

```
readcounts/AML31.sites            192,241 rows   chrom, start, stop
readcounts/AML31_tumor.readcounts 192,241 rows   bam-readcount, same order
readcounts/AML31_normal.readcounts 192,241 rows  bam-readcount, same order
```

Depth distribution: tumor median **303×**, normal median **119×**.

This is the AML31 **discovery whole-genome sequencing**, not the validation capture.
The AML31 site states the project produced ">300× whole genome coverage", and its
methods describe the validation capture as ~1,500×. The depths match the former.

That is the right side of the wall. The capture data is what defines the labels; the
WGS is what a reviewer would have been looking at. Keeping the WGS visible and the
capture hidden preserves the plan's core separation, at a depth 6× greater than
Barnell's downsampled 50×/30×.

Two further points:

* `data/aml31/train.pkl` carries features for the same 192,241 sites and, once decoded,
  the REF and ALT alleles — which `AML31.sites` alone does not have. But every
  continuous feature in it is **min–max normalised** by DeepSVR's `PrepareData`, so raw
  counts are not recoverable from the pickle. We take the alleles from the pickle and
  the counts from the raw `.readcounts` files.
* `data/aml31/AML31_data.pkl` has **198,814** rows — exactly the AML31 "sites selected
  for deep validation" count — but a bare `RangeIndex`. Its coordinates were dropped, so
  the 6,573 rows it holds beyond the 192,241 cannot be identified.

## 5. The label sources that did survive

Both lists are downloadable from the AML31 supplementary site:

* `suppTable_platinumList.tsv` — **1,343** platinum SNVs, GRCh37, with per-platform
  read counts (WGS, exome, capture, Ion Torrent, RMG capture, RNA-seq, across normal /
  primary / relapse).
* `suppTable_goldList.tsv` — **3,958 rows / 3,944 unique** gold SNVs, platinum a strict
  subset, with the capture validation read counts.

Joined against the 192,241 candidates: **1,336 of 1,343** platinum and **3,879 of
3,944** gold are present. All 1,336 platinum candidates fall inside the capture design.
The seven missing platinum sites are simply not in the DeepSVR site list.

Also recovered: `AML31_200k_snvs_custom_hg19.bed`, the NimbleGen capture design. 191,477
of the 192,241 candidates are tiled by it; the other 764 have no orthogonal evidence
either way and are excluded from the benchmark rather than called negative.

## 6. What is genuinely unavailable

| object | status |
|---|---|
| Barnell's 300 reviewed variants | never published; not in any surviving artefact |
| Barnell's 5,090 / 143,042 manifests | never published |
| the four reviewers' IGVNav outputs | never published; not in `igvnav` history |
| 30×/50× GRCh38 downsampled BAMs | never deposited; the full-depth data is dbGaP `phs000159` |
| AML31 Supplemental Dataset 1 (371,976 calls, per-caller) | dbGaP `phs000159` |
| AML31 Supplemental Dataset 2 (198,814 sites, validation read counts) | dbGaP `phs000159` |
| AML31 WGS reads (`SRR2470200`, `SRR2177258`) | ENA returns *"Protected file(s). Go to dbGaP"* |

Dataset 2 is the painful one: it is the per-site orthogonal read-count table, and with
it the strict label rule could use raw validation evidence rather than platinum/gold
membership. Only the **column definitions** for it are public.

## 7. Consequences for the benchmark

**The exact Barnell reproduction is off the table.** Reproducing `MuTect ∪ VarScan` on
30×/50× downsampled GRCh38 BAMs requires the BAMs. The plan's count assertions
(143,042 / 5,090 / 1,186 / 3,904) therefore cannot be evaluated at all, let alone
asserted, and no set built here is called the Barnell 300.

**Read-level text and pileup images are off the table**, for the same reason: both need
alignments. What survives is `bam-readcount`'s per-allele aggregate, which is the
structured summary of Representation A — and a considerably richer one than the plan
sketched, since it carries strand split, base and mapping quality, position within read,
distance to the read 3′ end, per-read mismatch rate, and post-clipping read length for
*every* allele. Those cover most of Barnell's artifact vocabulary directly (D, LM, MM,
E, LVF, LCT, LCN, NCN, TN, MV), and adding ±25 bp of reference context covers the
repeat-structure tags (MN, DN, TR). The tags that genuinely need alignments — SSE
(same start/end), SI/SIO (short insert), AI (adjacent indel), HDR — are not recoverable.

**What is left is still the experiment the plan describes**: ordinary discovery
sequencing evidence in, independent orthogonal validation as hidden truth, with the
labels never visible to the model.

### Caveats to record now

1. **Depth mismatch.** Evidence is shown at ~300× tumor / ~120× normal, not Barnell's
   50×/30×. Allele fractions are better resolved than a reviewer would have had.
   Down-thinning the counts is possible but would leave the quality averages measured
   at full depth, so it is not done here.
2. **Label independence is strong but not absolute.** The AML31 platinum definition
   started from the validation array and used the capture data re-aligned by seven
   aligners, but the project's wider adjudication drew on multiple platforms including
   deep exome. The labels are not a purely orthogonal readout of the capture alone.
   Barnell inherited the same coupling.
3. **The candidate universe is an approximation.** The benchmark's universe is defined
   by an explicit prefilter over the discovery read counts (`configs/labels.yaml`), not
   by `MuTect ∪ VarScan`. It is named as an approximation everywhere it appears.
4. **Negatives rest on absence from the gold list.** For a site targeted by the capture
   and sequenced deeply, absence from both platinum and gold is the AML31 project's own
   judgement that the orthogonal data did not support it. That is weaker than reading
   the validation counts directly, which is what Dataset 2 would give us.
5. **Class noise is measured, not assumed.** Under the Barnell rule
   (`non-platinum == false positive`), 2.7% of the negatives in our candidate universe
   are in the AML31 gold list — variants the project itself thought might be real.
   `scripts/04_candidate_universe_stats.py` prints this across prefilter settings. The
   strict label system drops them.

## 8. Reference points from the historical experiment

For comparison — carefully, since the variant set is not the same:

* Barnell's four novice reviewers scored **77.4%** accuracy on the balanced 300 before
  reading the SOP and **94.1%** after (+16.7%, *p* = 0.0298).
* Inter-reviewer correlation rose from **80.7** to **93.4** points (+12.7%, *p* < 0.0001).
* DeepSVR's own AML31 analysis — a classifier over these same readcount features,
  trained on other samples, scoring platinum membership over all 192,241 sites —
  reported **AUROC 0.970** (deep learning) and **0.968** (random forest). That is the
  closest existing machine baseline for this exact task and data, and it is *not*
  balanced-accuracy on a 300-variant sample.

Any statement of the form "the model beats/matches human reviewers" has to carry the
caveat that the variants, the depth, and the representation all differ.

## 9. Contacting the authors

Worth doing independently of the above, for: the 300-row IGVNav input BED; the 5,090-row
candidate list; the four reviewers' IGVNav outputs; the 30×/50× BAMs or the exact
downsampling seed; and AML31 Supplemental Dataset 2. None of the work here is blocked on
a reply.
