# Experiment report: xai-invariance-v3.1

## Pair filtering

| Measure | Value |
|---|---:|
| Input pairs | 200 |
| Valid transformations | 200 |
| Accepted pairs | 43 |
| Rejected after detector decision change | 12 |

| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | Transformation rejected | Length ratio | Fact preservation | Negated relation preservation | SBERT | NLI | Decision changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paraphrase | 200 | 43 | 6 | 37 | 0 | 8 | 87 | 27 | 6 | 17 | 12 |

## Transformation impact

| Measure | Value |
|---|---:|
| Changed words (synonyms) | 0 / 0 |
| Changed-word rate | — |
| Median pair-level changed-word rate | — |
| Mean absolute change in p_chatgpt | 0.277 |
| Median absolute change in p_chatgpt | 0.000 |
| Maximum absolute change in p_chatgpt | 0.999 |

## Detector decisions

| Text version | Human (0) | ChatGPT (1) |
|---|---:|---:|
| Original | 100 | 100 |
| Transformed | 49 | 151 |

## Invariance metrics

| Transformation | Method | Pairs | Alignment coverage | Spearman mean | Spearman median | Top-k Jaccard mean | Top-k Jaccard median |
|---|---|---:|---:|---:|---:|---:|---:|
| paraphrase | ig | 43 | 0.868 | 0.437 | 0.486 | 0.247 | 0.250 |
| paraphrase | lime | 43 | 0.868 | 0.073 | 0.070 | 0.106 | 0.077 |
| paraphrase | shap | 43 | 0.868 | 0.276 | 0.303 | 0.208 | 0.176 |

## Ranking of XAI methods

Methods ranked by mean spearman within each transformation, rank averaged over transformations. Values: mean [bootstrap CI].

| Rank | Method | Mean rank | paraphrase |
|---:|---|---:|---:|
| 1 | ig | 1.00 | 0.437 [0.377, 0.490] |
| 2 | shap | 2.00 | 0.276 [0.180, 0.355] |
| 3 | lime | 3.00 | 0.073 [0.036, 0.108] |

## Results with baselines

Normalized = (mean - random) / (rerun - random). It is left empty when the rerun baseline is less than 0.1 above the random one.

| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | Normalized [CI] |
|---|---|---|---:|---:|---:|---:|---:|
| paraphrase | ig | cosine | 43 | 0.638 [0.540, 0.729] | 0.451 | 1.000 | 0.340 [0.259, 0.433] |
| paraphrase | ig | spearman | 43 | 0.437 [0.377, 0.490] | 0.002 | 1.000 | 0.436 [0.374, 0.491] |
| paraphrase | ig | top_k_jaccard | 43 | 0.247 [0.210, 0.288] | 0.060 | 1.000 | 0.199 [0.160, 0.243] |
| paraphrase | lime | cosine | 43 | 0.345 [0.289, 0.397] | 0.280 | 0.448 | 0.384 [0.167, 0.705] |
| paraphrase | lime | spearman | 43 | 0.073 [0.036, 0.108] | -0.000 | 0.195 | 0.378 [0.179, 0.662] |
| paraphrase | lime | top_k_jaccard | 43 | 0.106 [0.081, 0.136] | 0.057 | 0.146 | — |
| paraphrase | shap | cosine | 43 | 0.520 [0.451, 0.581] | 0.313 | 1.000 | 0.301 [0.235, 0.367] |
| paraphrase | shap | spearman | 43 | 0.276 [0.180, 0.355] | 0.000 | 1.000 | 0.276 [0.180, 0.354] |
| paraphrase | shap | top_k_jaccard | 43 | 0.208 [0.166, 0.251] | 0.060 | 1.000 | 0.157 [0.112, 0.203] |

## Results by label

Pairs with human and ChatGPT originals aggregated separately. Values: mean [bootstrap CI] and normalized score (empty when the rerun baseline is less than 0.1 above the random one).

| Transformation | Method | Metric | Human pairs | Human mean [CI] | Human normalized | ChatGPT pairs | ChatGPT mean [CI] | ChatGPT normalized |
|---|---|---|---:|---:|---:|---:|---:|---:|
| paraphrase | ig | cosine | 6 | -0.081 [-0.321, 0.159] | 0.088 | 37 | 0.755 [0.716, 0.784] | 0.449 |
| paraphrase | ig | spearman | 6 | 0.054 [-0.072, 0.179] | 0.050 | 37 | 0.500 [0.467, 0.534] | 0.499 |
| paraphrase | ig | top_k_jaccard | 6 | 0.137 [0.069, 0.205] | 0.084 | 37 | 0.265 [0.227, 0.305] | 0.218 |
| paraphrase | lime | cosine | 6 | 0.066 [-0.053, 0.185] | 0.041 | 37 | 0.390 [0.348, 0.436] | 0.670 |
| paraphrase | lime | spearman | 6 | -0.015 [-0.110, 0.057] | -0.021 | 37 | 0.088 [0.050, 0.128] | 0.594 |
| paraphrase | lime | top_k_jaccard | 6 | 0.107 [0.052, 0.171] | 0.163 | 37 | 0.106 [0.080, 0.139] | — |
| paraphrase | shap | cosine | 6 | 0.139 [0.030, 0.259] | 0.179 | 37 | 0.581 [0.526, 0.632] | 0.334 |
| paraphrase | shap | spearman | 6 | 0.122 [-0.013, 0.258] | 0.125 | 37 | 0.301 [0.199, 0.393] | 0.301 |
| paraphrase | shap | top_k_jaccard | 6 | 0.107 [0.026, 0.205] | 0.047 | 37 | 0.224 [0.180, 0.270] | 0.175 |

## Explanation time

| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |
|---|---|---:|---:|---:|---:|
| ig | cuda | 86 | 0.248 | 0.237 | 21.285 |
| lime | cuda | 129 | 1.933 | 1.874 | 249.313 |
| shap | cuda | 86 | 1.057 | 0.997 | 90.920 |

## Least stable explanation pairs

| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |
|---|---|---:|---:|---:|
| hc3-5909-chatgpt-0-paraphrase | shap | -0.661 | 0.043 | 0.000 |
| hc3-17513-chatgpt-2-paraphrase | shap | -0.377 | 0.130 | 0.000 |
| hc3-10121-human-2-paraphrase | ig | -0.234 | 0.273 | 0.248 |

### hc3-5909-chatgpt-0-paraphrase

**Source:** reddit_eli5  
**Question:** Why is it so common for kids to dislike vegetables I had never thought about why kids are commonly averse to eating vegetables , and now I ca n't seem to think of a reason why . Explain like I'm five.

### hc3-17513-chatgpt-2-paraphrase

**Source:** open_qa  
**Question:** what is sado masochism

### hc3-10121-human-2-paraphrase

**Source:** reddit_eli5  
**Question:** Why is gold the basis of global economy ? I am pretty sure there must were some damned good reasons why it was agreed upon . What were they ? And do those reasons make sense today ? Explain like I'm five.
