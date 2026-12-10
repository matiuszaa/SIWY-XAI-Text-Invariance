# Experiment report: pilot

## Pair filtering

| Measure | Value |
|---|---:|
| Input pairs | 90 |
| Valid transformations | 90 |
| Accepted pairs | 69 |
| Rejected after detector decision change | 14 |

| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | Transformation rejected | Length ratio | SBERT | Decision changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| backtranslation | 30 | 22 | 7 | 15 | 0 | 1 | 0 | 7 |
| paraphrase | 30 | 18 | 3 | 15 | 0 | 2 | 3 | 7 |
| synonyms | 30 | 29 | 15 | 14 | 0 | 0 | 1 | 0 |

## Transformation impact

| Measure | Value |
|---|---:|
| Changed words (synonyms) | 131 / 2656 |
| Changed-word rate | 0.049 |
| Median pair-level changed-word rate | 0.049 |
| Mean absolute change in p_chatgpt | 0.203 |
| Median absolute change in p_chatgpt | 0.000 |
| Maximum absolute change in p_chatgpt | 0.999 |

## Detector decisions

| Text version | Human (0) | ChatGPT (1) |
|---|---:|---:|
| Original | 45 | 45 |
| Transformed | 26 | 64 |

## Invariance metrics

| Transformation | Method | Pairs | Alignment coverage | Spearman mean | Spearman median | Top-k Jaccard mean | Top-k Jaccard median |
|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | 22 | 0.983 | 0.549 | 0.615 | 0.302 | 0.333 |
| backtranslation | lime | 22 | 0.983 | 0.170 | 0.155 | 0.175 | 0.143 |
| backtranslation | shap | 22 | 0.983 | 0.534 | 0.715 | 0.375 | 0.392 |
| paraphrase | ig | 18 | 0.849 | 0.457 | 0.474 | 0.253 | 0.294 |
| paraphrase | lime | 18 | 0.849 | 0.133 | 0.152 | 0.116 | 0.106 |
| paraphrase | shap | 18 | 0.849 | 0.283 | 0.277 | 0.194 | 0.158 |
| synonyms | ig | 29 | 1.000 | 0.843 | 0.866 | 0.633 | 0.636 |
| synonyms | lime | 29 | 1.000 | 0.416 | 0.376 | 0.344 | 0.333 |
| synonyms | shap | 29 | 1.000 | 0.791 | 0.913 | 0.627 | 0.667 |

## Ranking of XAI methods

Methods ranked by mean spearman within each transformation, rank averaged over transformations. Values: mean [bootstrap CI].

| Rank | Method | Mean rank | backtranslation | paraphrase | synonyms |
|---:|---|---:|---:|---:|---:|
| 1 | ig | 1.00 | 0.549 [0.451, 0.632] | 0.457 [0.375, 0.529] | 0.843 [0.795, 0.886] |
| 2 | shap | 2.00 | 0.534 [0.388, 0.672] | 0.283 [0.147, 0.427] | 0.791 [0.687, 0.876] |
| 3 | lime | 3.00 | 0.170 [0.109, 0.244] | 0.133 [0.086, 0.181] | 0.416 [0.302, 0.543] |

## Results with baselines

Normalized = (mean - random) / (rerun - random). It is left empty when the rerun baseline is less than 0.1 above the random one.

| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | Normalized [CI] |
|---|---|---|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 22 | 0.644 [0.465, 0.793] | 0.404 | 1.000 | 0.402 [0.272, 0.557] |
| backtranslation | ig | spearman | 22 | 0.549 [0.451, 0.632] | 0.001 | 1.000 | 0.549 [0.451, 0.631] |
| backtranslation | ig | top_k_jaccard | 22 | 0.302 [0.256, 0.347] | 0.058 | 1.000 | 0.259 [0.211, 0.307] |
| backtranslation | lime | cosine | 22 | 0.375 [0.266, 0.476] | 0.233 | 0.530 | 0.476 [0.227, 0.785] |
| backtranslation | lime | spearman | 22 | 0.170 [0.109, 0.244] | -0.003 | 0.228 | 0.750 [0.491, 1.071] |
| backtranslation | lime | top_k_jaccard | 22 | 0.175 [0.137, 0.216] | 0.058 | 0.246 | 0.621 [0.404, 0.965] |
| backtranslation | shap | cosine | 22 | 0.629 [0.449, 0.791] | 0.264 | 1.000 | 0.496 [0.309, 0.690] |
| backtranslation | shap | spearman | 22 | 0.534 [0.388, 0.672] | 0.000 | 1.000 | 0.534 [0.387, 0.672] |
| backtranslation | shap | top_k_jaccard | 22 | 0.375 [0.303, 0.441] | 0.059 | 1.000 | 0.336 [0.259, 0.407] |
| paraphrase | ig | cosine | 18 | 0.657 [0.506, 0.778] | 0.484 | 1.000 | 0.336 [0.225, 0.482] |
| paraphrase | ig | spearman | 18 | 0.457 [0.375, 0.529] | -0.001 | 1.000 | 0.458 [0.376, 0.530] |
| paraphrase | ig | top_k_jaccard | 18 | 0.253 [0.193, 0.313] | 0.059 | 1.000 | 0.206 [0.141, 0.271] |
| paraphrase | lime | cosine | 18 | 0.417 [0.337, 0.497] | 0.310 | 0.520 | 0.509 [0.276, 0.991] |
| paraphrase | lime | spearman | 18 | 0.133 [0.086, 0.181] | -0.002 | 0.229 | 0.586 [0.340, 0.936] |
| paraphrase | lime | top_k_jaccard | 18 | 0.116 [0.086, 0.149] | 0.060 | 0.188 | 0.436 [0.164, 0.948] |
| paraphrase | shap | cosine | 18 | 0.541 [0.432, 0.642] | 0.337 | 1.000 | 0.307 [0.218, 0.414] |
| paraphrase | shap | spearman | 18 | 0.283 [0.147, 0.427] | -0.001 | 1.000 | 0.284 [0.147, 0.428] |
| paraphrase | shap | top_k_jaccard | 18 | 0.194 [0.139, 0.253] | 0.059 | 1.000 | 0.143 [0.082, 0.207] |
| synonyms | ig | cosine | 29 | 0.931 [0.901, 0.958] | 0.447 | 1.000 | 0.875 [0.818, 0.924] |
| synonyms | ig | spearman | 29 | 0.843 [0.795, 0.886] | 0.000 | 1.000 | 0.843 [0.795, 0.885] |
| synonyms | ig | top_k_jaccard | 29 | 0.633 [0.547, 0.722] | 0.059 | 1.000 | 0.609 [0.519, 0.704] |
| synonyms | lime | cosine | 29 | 0.583 [0.477, 0.678] | 0.192 | 0.504 | 1.252 [0.950, 1.671] |
| synonyms | lime | spearman | 29 | 0.416 [0.302, 0.543] | -0.002 | 0.269 | 1.544 [1.124, 2.122] |
| synonyms | lime | top_k_jaccard | 29 | 0.344 [0.257, 0.449] | 0.058 | 0.239 | 1.578 [1.067, 2.354] |
| synonyms | shap | cosine | 29 | 0.889 [0.840, 0.933] | 0.239 | 1.000 | 0.854 [0.784, 0.915] |
| synonyms | shap | spearman | 29 | 0.791 [0.687, 0.876] | 0.000 | 1.000 | 0.791 [0.687, 0.875] |
| synonyms | shap | top_k_jaccard | 29 | 0.627 [0.527, 0.728] | 0.059 | 1.000 | 0.604 [0.498, 0.711] |

## Explanation time

| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |
|---|---|---:|---:|---:|---:|
| ig | cuda | 99 | 0.601 | 0.566 | 59.501 |
| lime | cuda | 129 | 6.889 | 6.156 | 888.691 |
| shap | cuda | 99 | 3.745 | 3.596 | 370.716 |

## Least stable explanation pairs

| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |
|---|---|---:|---:|---:|
| hc3-17191-chatgpt-0-paraphrase | shap | -0.379 | 0.077 | 0.000 |
| hc3-9016-human-1-backtranslation | shap | -0.200 | 0.043 | 0.100 |
| hc3-19085-human-0-paraphrase | shap | -0.153 | 0.000 | 0.002 |

### hc3-17191-chatgpt-0-paraphrase

**Source:** open_qa  
**Question:** what is the capacity of the cowboy stadium

### hc3-9016-human-1-backtranslation

**Source:** reddit_eli5  
**Question:** What happened to Tebow , why do NFL teams dislike him exactly ? I 'm just wondering . I 've never seen him play during his stay at the Patriots , is he just uncoordinated or what ? Explain like I'm five.

### hc3-19085-human-0-paraphrase

**Source:** wiki_csai  
**Question:** Please explain what is "Axiomatic system"
