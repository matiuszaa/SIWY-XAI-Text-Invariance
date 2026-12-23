# Experiment report: xai-invariance-pilot-v2

## Pair filtering

| Measure | Value |
|---|---:|
| Input pairs | 150 |
| Valid transformations | 149 |
| Accepted pairs | 58 |
| Rejected after detector decision change | 3 |

| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | Transformation rejected | Length ratio | Fact preservation | SBERT | NLI | Decision changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| backtranslation | 50 | 15 | 5 | 10 | 0 | 1 | 25 | 0 | 7 | 2 |
| paraphrase | 50 | 6 | 0 | 6 | 0 | 5 | 31 | 1 | 6 | 1 |
| synonyms | 50 | 37 | 20 | 17 | 1 | 0 | 3 | 0 | 9 | 0 |

## Transformation impact

| Measure | Value |
|---|---:|
| Changed words (synonyms) | 49 / 4585 |
| Changed-word rate | 0.011 |
| Median pair-level changed-word rate | 0.011 |
| Mean absolute change in p_chatgpt | 0.173 |
| Median absolute change in p_chatgpt | 0.000 |
| Maximum absolute change in p_chatgpt | 0.999 |

## Detector decisions

| Text version | Human (0) | ChatGPT (1) |
|---|---:|---:|
| Original | 74 | 75 |
| Transformed | 48 | 101 |

## Invariance metrics

| Transformation | Method | Pairs | Alignment coverage | Spearman mean | Spearman median | Top-k Jaccard mean | Top-k Jaccard median |
|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | 15 | 0.988 | 0.601 | 0.613 | 0.292 | 0.300 |
| backtranslation | lime | 15 | 0.988 | 0.092 | 0.095 | 0.116 | 0.111 |
| backtranslation | shap | 15 | 0.988 | 0.469 | 0.474 | 0.301 | 0.304 |
| paraphrase | ig | 6 | 0.816 | 0.213 | 0.327 | 0.191 | 0.101 |
| paraphrase | lime | 6 | 0.816 | 0.134 | 0.096 | 0.091 | 0.094 |
| paraphrase | shap | 6 | 0.816 | 0.267 | 0.309 | 0.170 | 0.183 |
| synonyms | ig | 37 | 1.000 | 0.941 | 0.990 | 0.807 | 0.818 |
| synonyms | lime | 37 | 1.000 | 0.252 | 0.228 | 0.225 | 0.167 |
| synonyms | shap | 37 | 1.000 | 0.928 | 0.976 | 0.809 | 0.846 |

## Ranking of XAI methods

Methods ranked by mean spearman within each transformation, rank averaged over transformations. Values: mean [bootstrap CI].

| Rank | Method | Mean rank | backtranslation | paraphrase | synonyms |
|---:|---|---:|---:|---:|---:|
| 1 | ig | 1.33 | 0.601 [0.528, 0.670] | 0.213 [-0.140, 0.470] | 0.941 [0.909, 0.967] |
| 2 | shap | 1.67 | 0.469 [0.309, 0.640] | 0.267 [-0.029, 0.588] | 0.928 [0.895, 0.958] |
| 3 | lime | 3.00 | 0.092 [0.030, 0.154] | 0.134 [0.036, 0.252] | 0.252 [0.196, 0.308] |

## Results with baselines

Normalized = (mean - random) / (rerun - random). It is left empty when the rerun baseline is less than 0.1 above the random one.

| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | Normalized [CI] |
|---|---|---|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 15 | 0.710 [0.546, 0.845] | 0.458 | 1.000 | 0.465 [0.341, 0.624] |
| backtranslation | ig | spearman | 15 | 0.601 [0.528, 0.670] | -0.001 | 1.000 | 0.602 [0.528, 0.670] |
| backtranslation | ig | top_k_jaccard | 15 | 0.292 [0.223, 0.368] | 0.057 | 1.000 | 0.249 [0.177, 0.328] |
| backtranslation | lime | cosine | 15 | 0.287 [0.145, 0.419] | 0.250 | 0.508 | 0.143 [-0.079, 0.560] |
| backtranslation | lime | spearman | 15 | 0.092 [0.030, 0.154] | 0.005 | 0.219 | 0.410 [0.096, 0.834] |
| backtranslation | lime | top_k_jaccard | 15 | 0.116 [0.084, 0.149] | 0.059 | 0.189 | 0.440 [0.266, 0.708] |
| backtranslation | shap | cosine | 15 | 0.570 [0.378, 0.750] | 0.260 | 1.000 | 0.419 [0.243, 0.616] |
| backtranslation | shap | spearman | 15 | 0.469 [0.309, 0.640] | 0.001 | 1.000 | 0.468 [0.308, 0.639] |
| backtranslation | shap | top_k_jaccard | 15 | 0.301 [0.203, 0.396] | 0.057 | 1.000 | 0.259 [0.155, 0.359] |
| paraphrase | ig | cosine | 6 | 0.413 [-0.105, 0.775] | 0.322 | 1.000 | 0.134 [-0.008, 0.456] |
| paraphrase | ig | spearman | 6 | 0.213 [-0.140, 0.470] | -0.006 | 1.000 | 0.217 [-0.129, 0.475] |
| paraphrase | ig | top_k_jaccard | 6 | 0.191 [0.088, 0.295] | 0.061 | 1.000 | 0.138 [0.029, 0.251] |
| paraphrase | lime | cosine | 6 | 0.478 [0.399, 0.564] | 0.364 | 0.452 | — |
| paraphrase | lime | spearman | 6 | 0.134 [0.036, 0.252] | 0.004 | 0.182 | 0.728 [0.174, 3.186] |
| paraphrase | lime | top_k_jaccard | 6 | 0.091 [0.045, 0.133] | 0.061 | 0.109 | — |
| paraphrase | shap | cosine | 6 | 0.606 [0.488, 0.735] | 0.377 | 1.000 | 0.367 [0.206, 0.546] |
| paraphrase | shap | spearman | 6 | 0.267 [-0.029, 0.588] | -0.002 | 1.000 | 0.268 [-0.031, 0.588] |
| paraphrase | shap | top_k_jaccard | 6 | 0.170 [0.106, 0.232] | 0.059 | 1.000 | 0.118 [0.051, 0.182] |
| synonyms | ig | cosine | 37 | 0.969 [0.947, 0.986] | 0.446 | 1.000 | 0.944 [0.899, 0.975] |
| synonyms | ig | spearman | 37 | 0.941 [0.909, 0.967] | -0.002 | 1.000 | 0.941 [0.910, 0.967] |
| synonyms | ig | top_k_jaccard | 37 | 0.807 [0.741, 0.869] | 0.059 | 1.000 | 0.795 [0.725, 0.861] |
| synonyms | lime | cosine | 37 | 0.498 [0.438, 0.557] | 0.176 | 0.461 | 1.130 [1.011, 1.310] |
| synonyms | lime | spearman | 37 | 0.252 [0.196, 0.308] | 0.000 | 0.214 | 1.179 [0.977, 1.441] |
| synonyms | lime | top_k_jaccard | 37 | 0.225 [0.173, 0.278] | 0.059 | 0.216 | 1.057 [0.786, 1.405] |
| synonyms | shap | cosine | 37 | 0.959 [0.925, 0.982] | 0.232 | 1.000 | 0.946 [0.902, 0.977] |
| synonyms | shap | spearman | 37 | 0.928 [0.895, 0.958] | 0.001 | 1.000 | 0.928 [0.895, 0.958] |
| synonyms | shap | top_k_jaccard | 37 | 0.809 [0.744, 0.876] | 0.058 | 1.000 | 0.797 [0.728, 0.868] |

## Results by label

Pairs with human and ChatGPT originals aggregated separately. Values: mean [bootstrap CI] and normalized score (empty when the rerun baseline is less than 0.1 above the random one).

| Transformation | Method | Metric | Human pairs | Human mean [CI] | Human normalized | ChatGPT pairs | ChatGPT mean [CI] | ChatGPT normalized |
|---|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 5 | 0.398 [0.109, 0.686] | 0.307 | 10 | 0.866 [0.839, 0.892] | 0.646 |
| backtranslation | ig | spearman | 5 | 0.506 [0.362, 0.668] | 0.505 | 10 | 0.649 [0.597, 0.704] | 0.650 |
| backtranslation | ig | top_k_jaccard | 5 | 0.285 [0.130, 0.445] | 0.239 | 10 | 0.295 [0.235, 0.359] | 0.253 |
| backtranslation | lime | cosine | 5 | -0.014 [-0.192, 0.190] | -0.159 | 10 | 0.437 [0.350, 0.535] | 0.840 |
| backtranslation | lime | spearman | 5 | 0.006 [-0.110, 0.113] | 0.001 | 10 | 0.136 [0.083, 0.195] | 0.891 |
| backtranslation | lime | top_k_jaccard | 5 | 0.144 [0.100, 0.182] | 0.318 | 10 | 0.102 [0.063, 0.145] | — |
| backtranslation | shap | cosine | 5 | 0.138 [-0.044, 0.454] | 0.139 | 10 | 0.786 [0.704, 0.861] | 0.649 |
| backtranslation | shap | spearman | 5 | 0.181 [0.001, 0.413] | 0.181 | 10 | 0.613 [0.463, 0.763] | 0.612 |
| backtranslation | shap | top_k_jaccard | 5 | 0.142 [0.013, 0.329] | 0.089 | 10 | 0.381 [0.310, 0.464] | 0.344 |
| paraphrase | ig | cosine | 0 | — | — | 6 | 0.413 [-0.140, 0.771] | 0.134 |
| paraphrase | ig | spearman | 0 | — | — | 6 | 0.213 [-0.144, 0.444] | 0.217 |
| paraphrase | ig | top_k_jaccard | 0 | — | — | 6 | 0.191 [0.087, 0.295] | 0.138 |
| paraphrase | lime | cosine | 0 | — | — | 6 | 0.478 [0.399, 0.557] | — |
| paraphrase | lime | spearman | 0 | — | — | 6 | 0.134 [0.044, 0.252] | 0.728 |
| paraphrase | lime | top_k_jaccard | 0 | — | — | 6 | 0.091 [0.047, 0.130] | — |
| paraphrase | shap | cosine | 0 | — | — | 6 | 0.606 [0.484, 0.750] | 0.367 |
| paraphrase | shap | spearman | 0 | — | — | 6 | 0.267 [-0.041, 0.559] | 0.268 |
| paraphrase | shap | top_k_jaccard | 0 | — | — | 6 | 0.170 [0.102, 0.237] | 0.118 |
| synonyms | ig | cosine | 20 | 0.982 [0.961, 0.996] | 0.974 | 17 | 0.954 [0.912, 0.983] | 0.880 |
| synonyms | ig | spearman | 20 | 0.970 [0.947, 0.987] | 0.970 | 17 | 0.907 [0.844, 0.955] | 0.907 |
| synonyms | ig | top_k_jaccard | 20 | 0.884 [0.803, 0.957] | 0.877 | 17 | 0.717 [0.626, 0.804] | 0.699 |
| synonyms | lime | cosine | 20 | 0.539 [0.435, 0.637] | 1.096 | 17 | 0.450 [0.396, 0.508] | 1.290 |
| synonyms | lime | spearman | 20 | 0.324 [0.241, 0.407] | 1.083 | 17 | 0.167 [0.122, 0.211] | 1.479 |
| synonyms | lime | top_k_jaccard | 20 | 0.313 [0.237, 0.386] | 1.210 | 17 | 0.120 [0.094, 0.148] | — |
| synonyms | shap | cosine | 20 | 0.966 [0.907, 0.999] | 0.963 | 17 | 0.950 [0.925, 0.970] | 0.918 |
| synonyms | shap | spearman | 20 | 0.958 [0.917, 0.987] | 0.958 | 17 | 0.893 [0.835, 0.939] | 0.894 |
| synonyms | shap | top_k_jaccard | 20 | 0.902 [0.810, 0.973] | 0.896 | 17 | 0.699 [0.613, 0.782] | 0.681 |

## Explanation time

| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |
|---|---|---:|---:|---:|---:|
| ig | cuda | 99 | 0.210 | 0.186 | 20.754 |
| lime | cuda | 140 | 1.730 | 1.595 | 242.236 |
| shap | cuda | 99 | 1.160 | 1.016 | 114.868 |

## Least stable explanation pairs

| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |
|---|---|---:|---:|---:|
| hc3-6173-chatgpt-0-paraphrase | ig | -0.570 | 0.091 | 0.000 |
| hc3-17191-chatgpt-0-paraphrase | shap | -0.379 | 0.077 | 0.000 |
| hc3-14253-human-1-backtranslation | lime | -0.184 | 0.067 | 0.000 |

### hc3-6173-chatgpt-0-paraphrase

**Source:** reddit_eli5  
**Question:** Why do many people feel safer when they 're in bed with the blankets pulled up , even though blankets provide no actual protection ? Not a judgement . I totally do this , too . I just do n't understand it . Explain like I'm five.

### hc3-17191-chatgpt-0-paraphrase

**Source:** open_qa  
**Question:** what is the capacity of the cowboy stadium

### hc3-14253-human-1-backtranslation

**Source:** reddit_eli5  
**Question:** If languages simplify over time , why were they more complicated in the first place ? And what exactly determines whether a language at any point is going to become more complex or simpler ? Please explain like I'm five.
