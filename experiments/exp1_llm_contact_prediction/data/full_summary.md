## Headline - mean R-precision (bootstrap 95% CI over proteins)

### range = all

| model | n | R-precision | 95% CI | vs random |
|---|---:|---:|---|---:|
| Qwen3.5-9B:v7_confind_exactR | 22 | 0.0342 | [0.0155, 0.0564] | 1.47x |
| gpt-oss-20b:v7_confind_exactR_strategy | 278 | 0.0299 | [0.0250, 0.0358] | 2.11x |
| gpt-oss-20b:v7_confind_exactR | 554 | 0.0267 | [0.0244, 0.0292] | 2.21x |
| random | 554 | 0.0121 | [0.0109, 0.0133] | - |

### range = short

| model | n | R-precision | 95% CI | vs random |
|---|---:|---:|---|---:|
| Qwen3.5-9B:v7_confind_exactR | 22 | 0.0322 | [0.0115, 0.0562] | 1.35x |
| gpt-oss-20b:v7_confind_exactR_strategy | 278 | 0.0248 | [0.0193, 0.0310] | 0.93x |
| random | 554 | 0.0240 | [0.0210, 0.0272] | - |
| gpt-oss-20b:v7_confind_exactR | 554 | 0.0212 | [0.0177, 0.0250] | 0.88x |

### range = medium

| model | n | R-precision | 95% CI | vs random |
|---|---:|---:|---|---:|
| Qwen3.5-9B:v7_confind_exactR | 22 | 0.0375 | [0.0091, 0.0739] | 0.92x |
| gpt-oss-20b:v7_confind_exactR_strategy | 278 | 0.0264 | [0.0207, 0.0328] | 1.22x |
| gpt-oss-20b:v7_confind_exactR | 554 | 0.0214 | [0.0180, 0.0249] | 1.18x |
| random | 554 | 0.0182 | [0.0156, 0.0211] | - |

### range = long

| model | n | R-precision | 95% CI | vs random |
|---|---:|---:|---|---:|
| Qwen3.5-9B:v7_confind_exactR | 22 | 0.0318 | [0.0111, 0.0588] | 1.21x |
| gpt-oss-20b:v7_confind_exactR_strategy | 278 | 0.0184 | [0.0139, 0.0234] | 1.54x |
| gpt-oss-20b:v7_confind_exactR | 554 | 0.0149 | [0.0122, 0.0179] | 1.41x |
| random | 554 | 0.0106 | [0.0092, 0.0121] | - |

## Long-range R-precision vs published baselines (same 554 proteins)

| predictor | long-range R-precision | contacts@L (long) |
|---|---:|---:|
| Protenix-v2 - MSA (structure) | 0.795 | 0.465 |
| ESMFold2 (single-seq, structure) | 0.769 | 0.443 |
| ESMFold (single-seq, structure) | 0.732 | 0.418 |
| Protenix-v2 - single-seq (structure) | 0.572 | 0.326 |
| MarinFold contacts-v1 1.5B (rollout) | 0.485 | - |
| MarinFold contacts-v1 1.5B (pairwise) | 0.269 | 0.188 |
| **Qwen3.5-9B:v7_confind_exactR** (this experiment) | 0.032 | 0.030 |
| **gpt-oss-20b:v7_confind_exactR_strategy** (this experiment) | 0.018 | 0.014 |
| **gpt-oss-20b:v7_confind_exactR** (this experiment) | 0.015 | 0.012 |
| **random** (this experiment) | 0.011 | 0.011 |

## Degeneracy - is the output a prediction or an arithmetic sweep?

```
                                          n  errors  parse_fail  med_predicted  med_requested  frac_top_sep  frac_consecutive  med_out_tok    med_s             verdict
model                                                                                                                                                                  
Qwen3.5-9B:v7_confind_exactR            554     532         532            0.0          138.5        0.1216            0.0000      14240.5  213.745          predicting
Qwen3.5-9B:v7_confind_exactR_strategy   554     554         554            0.0          138.5           NaN               NaN          NaN      NaN          predicting
gpt-oss-20b:v7_confind_exactR           554       0           0          138.0          138.5        0.7742            0.9798       5442.5   51.865  DEGENERATE (sweep)
gpt-oss-20b:v7_confind_exactR_strategy  554     270         276            8.0          138.5        0.6602            0.9401      10919.5   94.730  DEGENERATE (sweep)
```

## Long-range R-precision by neff_tier

```
neff_tier                                 deep     low  marginal  orphan
model                                                                   
Qwen3.5-9B:v7_confind_exactR            0.0513     NaN       NaN     NaN
gpt-oss-20b:v7_confind_exactR           0.0178  0.0164    0.0073  0.0125
gpt-oss-20b:v7_confind_exactR_strategy  0.0240  0.0191    0.0076  0.0206
```

## Long-range R-precision by fold_verdict

```
fold_verdict                            novel_fold  redundant  same_fold
model                                                                   
Qwen3.5-9B:v7_confind_exactR                   NaN     0.0513        NaN
gpt-oss-20b:v7_confind_exactR               0.0051     0.0176     0.0168
gpt-oss-20b:v7_confind_exactR_strategy      0.0033     0.0196     0.0251
```

