# exp2 results

## `matched_hard`

| family       | label                                 |   n |   accuracy |   accuracy_lo95 |   accuracy_hi95 |   balanced_accuracy |   sensitivity |   specificity |   mcc |   auroc |
|:-------------|:--------------------------------------|----:|-----------:|----------------:|----------------:|--------------------:|--------------:|--------------:|------:|--------:|
| LLM          | openai/gpt-oss-20b (v2_sop)           | 501 |      0.597 |           0.553 |           0.639 |               0.596 |         0.976 |         0.216 | 0.296 |   0.574 |
| LLM          | openai/gpt-oss-120b (v1_bare)         | 502 |      0.584 |           0.538 |           0.627 |               0.584 |         0.896 |         0.271 | 0.214 |   0.57  |
| LLM          | openai/gpt-oss-120b (v2_sop)          | 502 |      0.578 |           0.534 |           0.622 |               0.578 |         0.908 |         0.247 | 0.207 |   0.557 |
| LLM          | zai-org/GLM-5.3 (v2_sop)              | 462 |      0.556 |           0.515 |           0.604 |               0.569 |         0.905 |         0.233 | 0.186 |   0.576 |
| classical ML | random forest                         | 502 |      0.633 |           0.59  |           0.675 |               0.633 |         0.972 |         0.295 | 0.363 |   0.75  |
| classical ML | logistic regression                   | 502 |      0.625 |           0.582 |           0.669 |               0.625 |         1     |         0.251 | 0.379 |   0.677 |
| classical ML | gradient boosting                     | 502 |      0.606 |           0.562 |           0.647 |               0.606 |         0.972 |         0.239 | 0.31  |   0.756 |
| classical ML | matched-features-only probe           | 502 |      0.502 |           0.46  |           0.546 |               0.502 |         0.813 |         0.191 | 0.005 |   0.538 |
| heuristic    | tumor ALT MAPQ >= 55                  | 502 |      0.659 |           0.618 |           0.699 |               0.659 |         0.96  |         0.359 | 0.399 |   0.772 |
| heuristic    | reviewer-style rule                   | 502 |      0.639 |           0.6   |           0.681 |               0.639 |         0.88  |         0.398 | 0.318 |   0.513 |
| heuristic    | tumor ALT base quality >= 30          | 502 |      0.598 |           0.554 |           0.639 |               0.598 |         0.988 |         0.207 | 0.313 |   0.652 |
| heuristic    | ALT strand-balanced (>=0.25 each way) | 502 |      0.588 |           0.544 |           0.627 |               0.588 |         0.98  |         0.195 | 0.283 |   0.59  |
| heuristic    | normal_ALT == 0                       | 502 |      0.55  |           0.506 |           0.594 |               0.55  |         0.924 |         0.175 | 0.15  |   0.55  |
| heuristic    | tumor_VAF >= 0.30                     | 502 |      0.508 |           0.468 |           0.552 |               0.508 |         0.785 |         0.231 | 0.019 |   0.513 |
| heuristic    | tumor_VAF >= 0.20                     | 502 |      0.5   |           0.458 |           0.544 |               0.5   |         0.813 |         0.187 | 0     |   0.513 |
| heuristic    | tumor_ALT >= 20                       | 502 |      0.5   |           0.456 |           0.546 |               0.5   |         0.92  |         0.08  | 0     |   0.554 |
| published    | DeepSVR (pretrained, tuned threshold) | 502 |      0.699 |           0.659 |           0.737 |               0.699 |         0.94  |         0.458 | 0.455 |   0.791 |
| published    | DeepSVR (pretrained)                  | 502 |      0.518 |           0.472 |           0.562 |               0.518 |         1     |         0.036 | 0.135 |   0.791 |

## `main`

| family       | label                                 |    n |   accuracy |   accuracy_lo95 |   accuracy_hi95 |   balanced_accuracy |   sensitivity |   specificity |   mcc |   auroc |
|:-------------|:--------------------------------------|-----:|-----------:|----------------:|----------------:|--------------------:|--------------:|--------------:|------:|--------:|
| LLM          | openai/gpt-oss-20b (v2_sop)           |  999 |      0.972 |           0.961 |           0.982 |               0.972 |         0.978 |         0.966 | 0.944 |   0.989 |
| LLM          | openai/gpt-oss-120b (v2_sop)          | 1000 |      0.948 |           0.934 |           0.962 |               0.948 |         0.928 |         0.968 | 0.897 |   0.986 |
| LLM          | openai/gpt-oss-120b (v1_bare)         | 1000 |      0.935 |           0.92  |           0.95  |               0.935 |         0.898 |         0.972 | 0.872 |   0.987 |
| classical ML | logistic regression                   | 1000 |      0.985 |           0.978 |           0.992 |               0.985 |         0.992 |         0.978 | 0.97  |   0.991 |
| classical ML | random forest                         | 1000 |      0.976 |           0.967 |           0.985 |               0.976 |         0.966 |         0.986 | 0.952 |   0.996 |
| classical ML | gradient boosting                     | 1000 |      0.976 |           0.966 |           0.985 |               0.976 |         0.966 |         0.986 | 0.952 |   0.996 |
| classical ML | matched-features-only probe           | 1000 |      0.912 |           0.895 |           0.929 |               0.912 |         0.836 |         0.988 | 0.834 |   0.93  |
| heuristic    | reviewer-style rule                   | 1000 |      0.944 |           0.93  |           0.958 |               0.944 |         0.9   |         0.988 | 0.891 |   0.928 |
| heuristic    | tumor_VAF >= 0.20                     | 1000 |      0.911 |           0.894 |           0.929 |               0.911 |         0.836 |         0.986 | 0.831 |   0.928 |
| heuristic    | tumor_VAF >= 0.30                     | 1000 |      0.904 |           0.886 |           0.923 |               0.904 |         0.82  |         0.988 | 0.82  |   0.928 |
| heuristic    | ALT strand-balanced (>=0.25 each way) | 1000 |      0.896 |           0.877 |           0.915 |               0.896 |         0.982 |         0.81  | 0.804 |   0.964 |
| heuristic    | tumor ALT base quality >= 30          | 1000 |      0.888 |           0.868 |           0.907 |               0.888 |         0.99  |         0.786 | 0.793 |   0.928 |
| heuristic    | tumor ALT MAPQ >= 55                  | 1000 |      0.746 |           0.719 |           0.771 |               0.746 |         0.964 |         0.528 | 0.547 |   0.776 |
| heuristic    | tumor_ALT >= 20                       | 1000 |      0.732 |           0.705 |           0.758 |               0.732 |         0.938 |         0.526 | 0.509 |   0.922 |
| heuristic    | normal_ALT == 0                       | 1000 |      0.71  |           0.683 |           0.737 |               0.71  |         0.922 |         0.498 | 0.464 |   0.714 |
| published    | DeepSVR (pretrained, tuned threshold) | 1000 |      0.937 |           0.921 |           0.952 |               0.937 |         0.938 |         0.936 | 0.874 |   0.973 |
| published    | DeepSVR (pretrained)                  | 1000 |      0.645 |           0.615 |           0.673 |               0.645 |         0.998 |         0.292 | 0.409 |   0.973 |

## `barnell_derived_300`

| family       | label                                 |   n |   accuracy |   accuracy_lo95 |   accuracy_hi95 |   balanced_accuracy |   sensitivity |   specificity |   mcc |   auroc |
|:-------------|:--------------------------------------|----:|-----------:|----------------:|----------------:|--------------------:|--------------:|--------------:|------:|--------:|
| LLM          | openai/gpt-oss-20b (v2_sop)           | 300 |      0.963 |           0.94  |           0.983 |               0.963 |         0.973 |         0.953 | 0.927 |   0.993 |
| LLM          | openai/gpt-oss-120b (v1_bare)         | 300 |      0.943 |           0.917 |           0.967 |               0.943 |         0.92  |         0.967 | 0.888 |   0.992 |
| LLM          | openai/gpt-oss-120b (v2_sop)          | 300 |      0.943 |           0.913 |           0.967 |               0.943 |         0.927 |         0.96  | 0.887 |   0.986 |
| classical ML | logistic regression                   | 300 |      0.987 |           0.973 |           0.997 |               0.987 |         0.993 |         0.98  | 0.973 |   0.989 |
| classical ML | random forest                         | 300 |      0.983 |           0.967 |           0.997 |               0.983 |         0.98  |         0.987 | 0.967 |   0.995 |
| classical ML | gradient boosting                     | 300 |      0.983 |           0.967 |           0.997 |               0.983 |         0.98  |         0.987 | 0.967 |   0.998 |
| classical ML | matched-features-only probe           | 300 |      0.9   |           0.863 |           0.933 |               0.9   |         0.807 |         0.993 | 0.814 |   0.926 |
| heuristic    | reviewer-style rule                   | 300 |      0.947 |           0.92  |           0.97  |               0.947 |         0.907 |         0.987 | 0.896 |   0.928 |
| heuristic    | tumor_VAF >= 0.20                     | 300 |      0.9   |           0.863 |           0.933 |               0.9   |         0.807 |         0.993 | 0.814 |   0.928 |
| heuristic    | tumor ALT base quality >= 30          | 300 |      0.9   |           0.863 |           0.933 |               0.9   |         0.993 |         0.807 | 0.814 |   0.929 |
| heuristic    | ALT strand-balanced (>=0.25 each way) | 300 |      0.9   |           0.863 |           0.933 |               0.9   |         0.98  |         0.82  | 0.81  |   0.968 |
| heuristic    | tumor_VAF >= 0.30                     | 300 |      0.897 |           0.863 |           0.933 |               0.897 |         0.8   |         0.993 | 0.809 |   0.928 |
| heuristic    | tumor_ALT >= 20                       | 300 |      0.73  |           0.68  |           0.78  |               0.73  |         0.947 |         0.513 | 0.51  |   0.923 |
| heuristic    | normal_ALT == 0                       | 300 |      0.723 |           0.67  |           0.773 |               0.723 |         0.9   |         0.547 | 0.477 |   0.727 |
| heuristic    | tumor ALT MAPQ >= 55                  | 300 |      0.71  |           0.66  |           0.76  |               0.71  |         0.96  |         0.46  | 0.485 |   0.788 |
| published    | DeepSVR (pretrained, tuned threshold) | 300 |      0.943 |           0.917 |           0.97  |               0.943 |         0.947 |         0.94  | 0.887 |   0.972 |
| published    | DeepSVR (pretrained)                  | 300 |      0.65  |           0.597 |           0.703 |               0.65  |         0.993 |         0.307 | 0.413 |   0.972 |

## Human reference (Barnell et al. 2019)

| condition | accuracy |
|---|---|
| novice reviewers, before SOP | 0.774 |
| novice reviewers, after SOP | 0.941 |

Different variants, different sequencing depth, different representation.
Read as a reference point, not a head-to-head comparison.
