# exp2 — protein–ligand contact identification: results

Scored from `dev_precision.csv` (427 rows) and `dev_diagnostics.csv` (140 rows).

## Headline — mean F1 over the residue set

| family | predictor | variant | scored vs | n | F1 | 95% CI | P | R | Jaccard | F1 (buffer) | pred | true |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| baseline | oracle | __baseline__ | native | 100 | **1.000** | [1.000, 1.000] | 1.000 | 1.000 | 1.000 | 1.000 | 12.1 | 12.1 |
| llm | openai/gpt-oss-20b | v2_criterion | native | 1 | **0.200** | [0.200, 0.200] | 0.111 | 1.000 | 0.111 | 0.202 | 99.0 | 11.0 |
| baseline | sticky_prior | __baseline__ | native | 100 | **0.167** | [0.143, 0.191] | 0.167 | 0.167 | 0.096 | 0.169 | 12.1 | 12.1 |
| llm | openai/gpt-oss-20b | v6_full_pdb | native | 4 | **0.094** | [0.000, 0.281] | 0.094 | 0.094 | 0.058 | 0.094 | 12.5 | 12.5 |
| llm | openai/gpt-oss-20b | v3_criterion_exactN | native | 6 | **0.079** | [0.012, 0.145] | 0.079 | 0.079 | 0.043 | 0.080 | 10.8 | 10.8 |
| baseline | random_k | __baseline__ | native | 100 | **0.067** | [0.052, 0.084] | 0.067 | 0.067 | 0.037 | 0.068 | 12.1 | 12.1 |
| llm | openai/gpt-oss-20b | v4_criterion_strategy | native | 3 | **0.067** | [0.000, 0.200] | 0.067 | 0.067 | 0.037 | 0.067 | 9.3 | 9.3 |
| baseline | file_position | __baseline__ | native | 100 | **0.040** | [0.024, 0.058] | 0.040 | 0.040 | 0.023 | 0.041 | 12.1 | 12.1 |
| llm | openai/gpt-oss-20b | v1_minimal | native | 2 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 16.0 | 17.5 |
| llm | openai/gpt-oss-20b | v5_seqonly | native | 1 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 10.0 | 10.0 |
| llm | openai/gpt-oss-20b | v7_mmcif | native | 2 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 11.5 | 11.5 |
| llm | openai/gpt-oss-20b | v8_lean_table | native | 2 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 9.5 | 16.5 |
| llm | openai/gpt-oss-20b | v9_ligand_displaced | displaced | 3 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 5.0 | 6.3 |
| llm | openai/gpt-oss-20b | v9_ligand_displaced | native | 3 | **0.000** | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 5.0 | 9.3 |

## Did it read the coordinates?

### Distance of false positives

A random guess sits 20–30 Å from the ligand; a model that read the coordinates and merely miscalibrated the cutoff sits at 5–6 Å. F1 scores both as wrong.

| predictor | variant | scored vs | n | median d_fp (Å) | min d_fp (Å) |
|---|---|---|---:|---:|---:|
| file_position | __baseline__ | native | 100 | 17.6 | 11.7 |
| openai/gpt-oss-20b | v1_minimal | native | 2 | 14.4 | 8.2 |
| openai/gpt-oss-20b | v2_criterion | native | 1 | 10.8 | 4.4 |
| openai/gpt-oss-20b | v3_criterion_exactN | native | 6 | 14.1 | 6.3 |
| openai/gpt-oss-20b | v4_criterion_strategy | native | 3 | 7.5 | 5.0 |
| openai/gpt-oss-20b | v5_seqonly | native | 1 | 13.4 | 8.3 |
| openai/gpt-oss-20b | v6_full_pdb | native | 4 | 17.5 | 11.7 |
| openai/gpt-oss-20b | v7_mmcif | native | 2 | 13.8 | 6.2 |
| openai/gpt-oss-20b | v8_lean_table | native | 2 | 17.5 | 12.5 |
| openai/gpt-oss-20b | v9_ligand_displaced | displaced | 3 | 20.0 | 13.7 |
| openai/gpt-oss-20b | v9_ligand_displaced | native | 3 | 20.6 | 15.5 |
| oracle | __baseline__ | native | 100 | — | — |
| random_k | __baseline__ | native | 100 | 13.9 | 6.3 |
| sticky_prior | __baseline__ | native | 100 | 13.0 | 5.3 |

### The displacement control

The same responses scored against the moved ligand's true contacts and against the deposited site. Computing geometry hits the first; recalling the published site hits the second.

| predictor | scored vs | n | F1 | precision | recall |
|---|---|---:|---:|---:|---:|
| openai/gpt-oss-20b | displaced | 3 | **0.000** | 0.000 | 0.000 |
| openai/gpt-oss-20b | native | 3 | **0.000** | 0.000 | 0.000 |

### The no-coordinates arm

`v5_seqonly` sees residue identities but no geometry. Whatever it scores is what priors alone are worth; a coordinate variant not clearly above it is not evidence of reading coordinates.

* **openai/gpt-oss-20b** — F1 0.000 over 1 structures with no coordinates at all

## Degeneracy diagnostics

`frac_consecutive` is the ligand-contact analogue of exp1's arithmetic sweep: a contiguous run of residue numbers. `frac_sticky` is the share of predicted residues drawn from the types that line binding sites in general; compare it to the background column, not to zero.

| predictor | variant | n | frac_consecutive | frac_sticky | (background) | n_pred | resname mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| openai/gpt-oss-20b | v1_minimal | 2 | 1.000 | 0.382 | 0.385 | 16.0 | 0.50 |
| openai/gpt-oss-20b | v2_criterion | 1 | 1.000 | 0.384 | 0.364 | 99.0 | 2.00 |
| openai/gpt-oss-20b | v3_criterion_exactN | 6 | 0.983 | 0.288 | 0.332 | 10.8 | 3.33 |
| openai/gpt-oss-20b | v4_criterion_strategy | 3 | 1.000 | 0.378 | 0.351 | 9.3 | 1.33 |
| openai/gpt-oss-20b | v5_seqonly | 1 | 1.000 | 0.400 | 0.308 | 10.0 | 0.00 |
| openai/gpt-oss-20b | v6_full_pdb | 4 | 0.978 | 0.345 | 0.375 | 12.5 | 4.50 |
| openai/gpt-oss-20b | v7_mmcif | 2 | 1.000 | 0.390 | 0.342 | 11.5 | 0.00 |
| openai/gpt-oss-20b | v8_lean_table | 2 | 1.000 | 0.367 | 0.351 | 9.5 | 0.00 |
| openai/gpt-oss-20b | v9_ligand_displaced | 3 | 0.875 | 0.444 | 0.343 | 5.0 | 0.33 |

## Outcomes and coverage

| predictor | variant | outcome | n |
|---|---|---|---:|
| openai/gpt-oss-20b | v1_minimal | ReasoningBudgetExhausted | 1 |
| openai/gpt-oss-20b | v1_minimal | ok | 2 |
| openai/gpt-oss-20b | v1_minimal | unparseable | 13 |
| openai/gpt-oss-20b | v2_criterion | ReasoningBudgetExhausted | 1 |
| openai/gpt-oss-20b | v2_criterion | ok | 1 |
| openai/gpt-oss-20b | v2_criterion | unparseable | 14 |
| openai/gpt-oss-20b | v3_criterion_exactN | ReasoningBudgetExhausted | 2 |
| openai/gpt-oss-20b | v3_criterion_exactN | ok | 6 |
| openai/gpt-oss-20b | v3_criterion_exactN | unparseable | 8 |
| openai/gpt-oss-20b | v4_criterion_strategy | ReasoningBudgetExhausted | 2 |
| openai/gpt-oss-20b | v4_criterion_strategy | ok | 3 |
| openai/gpt-oss-20b | v4_criterion_strategy | unparseable | 11 |
| openai/gpt-oss-20b | v5_seqonly | ok | 1 |
| openai/gpt-oss-20b | v5_seqonly | unparseable | 15 |
| openai/gpt-oss-20b | v6_full_pdb | ReasoningBudgetExhausted | 1 |
| openai/gpt-oss-20b | v6_full_pdb | ok | 4 |
| openai/gpt-oss-20b | v6_full_pdb | unparseable | 10 |
| openai/gpt-oss-20b | v7_mmcif | ReasoningBudgetExhausted | 3 |
| openai/gpt-oss-20b | v7_mmcif | ok | 2 |
| openai/gpt-oss-20b | v7_mmcif | unparseable | 8 |
| openai/gpt-oss-20b | v8_lean_table | ReasoningBudgetExhausted | 2 |
| openai/gpt-oss-20b | v8_lean_table | ok | 2 |
| openai/gpt-oss-20b | v8_lean_table | unparseable | 12 |
| openai/gpt-oss-20b | v9_ligand_displaced | ReasoningBudgetExhausted | 2 |
| openai/gpt-oss-20b | v9_ligand_displaced | ok | 3 |
| openai/gpt-oss-20b | v9_ligand_displaced | unparseable | 11 |

### Parse method

| predictor | variant | method | n |
|---|---|---|---:|
| openai/gpt-oss-20b | v1_minimal | json | 15 |
| openai/gpt-oss-20b | v1_minimal | none | 1 |
| openai/gpt-oss-20b | v2_criterion | json | 15 |
| openai/gpt-oss-20b | v2_criterion | none | 1 |
| openai/gpt-oss-20b | v3_criterion_exactN | json | 14 |
| openai/gpt-oss-20b | v3_criterion_exactN | none | 2 |
| openai/gpt-oss-20b | v4_criterion_strategy | json | 13 |
| openai/gpt-oss-20b | v4_criterion_strategy | none | 2 |
| openai/gpt-oss-20b | v4_criterion_strategy | regex | 1 |
| openai/gpt-oss-20b | v5_seqonly | json | 16 |
| openai/gpt-oss-20b | v6_full_pdb | json | 14 |
| openai/gpt-oss-20b | v6_full_pdb | none | 1 |
| openai/gpt-oss-20b | v7_mmcif | json | 10 |
| openai/gpt-oss-20b | v7_mmcif | none | 3 |
| openai/gpt-oss-20b | v8_lean_table | json | 13 |
| openai/gpt-oss-20b | v8_lean_table | none | 2 |
| openai/gpt-oss-20b | v8_lean_table | regex | 1 |
| openai/gpt-oss-20b | v9_ligand_displaced | json | 14 |
| openai/gpt-oss-20b | v9_ligand_displaced | none | 2 |

### Rejected items per response (mean)

| predictor | variant | n_unparseable | n_unknown_residue | n_not_protein | n_duplicate |
|---|---|---:|---:|---:|---:|
| openai/gpt-oss-20b | v1_minimal | 0.00 | 0.87 | 0.13 | 0.00 |
| openai/gpt-oss-20b | v2_criterion | 0.00 | 0.00 | 0.00 | 0.00 |
| openai/gpt-oss-20b | v3_criterion_exactN | 0.00 | 1.71 | 0.43 | 0.00 |
| openai/gpt-oss-20b | v4_criterion_strategy | 0.00 | 2.93 | 0.36 | 0.00 |
| openai/gpt-oss-20b | v5_seqonly | 0.00 | 0.00 | 0.00 | 0.00 |
| openai/gpt-oss-20b | v6_full_pdb | 0.00 | 3.57 | 1.36 | 0.00 |
| openai/gpt-oss-20b | v7_mmcif | 0.00 | 4.30 | 0.50 | 0.00 |
| openai/gpt-oss-20b | v8_lean_table | 0.00 | 4.00 | 1.57 | 0.00 |
| openai/gpt-oss-20b | v9_ligand_displaced | 0.00 | 1.50 | 0.43 | 0.00 |
