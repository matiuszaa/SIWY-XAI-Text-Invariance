# Experiment report: xai-invariance-v2

## Pair filtering

| Measure | Value |
|---|---:|
| Input pairs | 600 |
| Valid transformations | 594 |
| Accepted pairs | 256 |
| Rejected after detector decision change | 18 |

| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | Transformation rejected | Length ratio | Fact preservation | SBERT | NLI | Decision changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| backtranslation | 200 | 63 | 19 | 44 | 0 | 3 | 90 | 2 | 34 | 8 |
| paraphrase | 200 | 35 | 2 | 33 | 0 | 21 | 101 | 7 | 26 | 10 |
| synonyms | 200 | 158 | 76 | 82 | 6 | 0 | 0 | 0 | 36 | 0 |

## Transformation impact

| Measure | Value |
|---|---:|
| Changed words (synonyms) | 195 / 19132 |
| Changed-word rate | 0.010 |
| Median pair-level changed-word rate | 0.010 |
| Mean absolute change in p_chatgpt | 0.155 |
| Median absolute change in p_chatgpt | 0.000 |
| Maximum absolute change in p_chatgpt | 0.999 |

## Detector decisions

| Text version | Human (0) | ChatGPT (1) |
|---|---:|---:|
| Original | 297 | 297 |
| Transformed | 208 | 386 |

## Invariance metrics

| Transformation | Method | Pairs | Alignment coverage | Spearman mean | Spearman median | Top-k Jaccard mean | Top-k Jaccard median |
|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | 63 | 0.980 | 0.561 | 0.648 | 0.342 | 0.333 |
| backtranslation | lime | 63 | 0.980 | 0.081 | 0.087 | 0.122 | 0.120 |
| backtranslation | shap | 63 | 0.980 | 0.467 | 0.485 | 0.297 | 0.286 |
| paraphrase | ig | 35 | 0.851 | 0.405 | 0.411 | 0.223 | 0.200 |
| paraphrase | lime | 35 | 0.851 | 0.108 | 0.087 | 0.111 | 0.100 |
| paraphrase | shap | 35 | 0.851 | 0.329 | 0.329 | 0.219 | 0.200 |
| synonyms | ig | 158 | 1.000 | 0.931 | 0.988 | 0.815 | 0.857 |
| synonyms | lime | 158 | 1.000 | 0.218 | 0.163 | 0.191 | 0.143 |
| synonyms | shap | 158 | 1.000 | 0.937 | 0.972 | 0.811 | 0.833 |

## Ranking of XAI methods

Methods ranked by mean spearman within each transformation, rank averaged over transformations. Values: mean [bootstrap CI].

| Rank | Method | Mean rank | backtranslation | paraphrase | synonyms |
|---:|---|---:|---:|---:|---:|
| 1 | ig | 1.33 | 0.561 [0.491, 0.627] | 0.405 [0.322, 0.472] | 0.931 [0.898, 0.954] |
| 2 | shap | 1.67 | 0.467 [0.375, 0.552] | 0.329 [0.233, 0.424] | 0.937 [0.924, 0.951] |
| 3 | lime | 3.00 | 0.081 [0.048, 0.113] | 0.108 [0.074, 0.144] | 0.218 [0.189, 0.250] |

## Results with baselines

Normalized = (mean - random) / (rerun - random). It is left empty when the rerun baseline is less than 0.1 above the random one.

| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | Normalized [CI] |
|---|---|---|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 63 | 0.636 [0.520, 0.739] | 0.385 | 1.000 | 0.407 [0.308, 0.517] |
| backtranslation | ig | spearman | 63 | 0.561 [0.491, 0.627] | 0.001 | 1.000 | 0.560 [0.492, 0.627] |
| backtranslation | ig | top_k_jaccard | 63 | 0.342 [0.294, 0.396] | 0.058 | 1.000 | 0.302 [0.250, 0.358] |
| backtranslation | lime | cosine | 63 | 0.292 [0.231, 0.342] | 0.220 | 0.421 | 0.355 [0.167, 0.584] |
| backtranslation | lime | spearman | 63 | 0.081 [0.048, 0.113] | -0.001 | 0.178 | 0.459 [0.265, 0.689] |
| backtranslation | lime | top_k_jaccard | 63 | 0.122 [0.103, 0.141] | 0.058 | 0.162 | 0.611 [0.413, 0.875] |
| backtranslation | shap | cosine | 63 | 0.552 [0.451, 0.642] | 0.248 | 1.000 | 0.404 [0.305, 0.496] |
| backtranslation | shap | spearman | 63 | 0.467 [0.375, 0.552] | 0.004 | 1.000 | 0.465 [0.373, 0.550] |
| backtranslation | shap | top_k_jaccard | 63 | 0.297 [0.251, 0.342] | 0.057 | 1.000 | 0.254 [0.206, 0.303] |
| paraphrase | ig | cosine | 35 | 0.651 [0.521, 0.754] | 0.489 | 1.000 | 0.316 [0.211, 0.436] |
| paraphrase | ig | spearman | 35 | 0.405 [0.322, 0.472] | 0.002 | 1.000 | 0.404 [0.321, 0.471] |
| paraphrase | ig | top_k_jaccard | 35 | 0.223 [0.181, 0.275] | 0.059 | 1.000 | 0.175 [0.130, 0.230] |
| paraphrase | lime | cosine | 35 | 0.384 [0.342, 0.430] | 0.296 | 0.427 | 0.671 [0.412, 1.081] |
| paraphrase | lime | spearman | 35 | 0.108 [0.074, 0.144] | 0.000 | 0.175 | 0.616 [0.392, 0.950] |
| paraphrase | lime | top_k_jaccard | 35 | 0.111 [0.086, 0.145] | 0.059 | 0.130 | — |
| paraphrase | shap | cosine | 35 | 0.612 [0.550, 0.669] | 0.358 | 1.000 | 0.396 [0.319, 0.474] |
| paraphrase | shap | spearman | 35 | 0.329 [0.233, 0.424] | 0.000 | 1.000 | 0.329 [0.232, 0.423] |
| paraphrase | shap | top_k_jaccard | 35 | 0.219 [0.189, 0.250] | 0.059 | 1.000 | 0.170 [0.139, 0.204] |
| synonyms | ig | cosine | 158 | 0.951 [0.922, 0.975] | 0.416 | 1.000 | 0.916 [0.869, 0.956] |
| synonyms | ig | spearman | 158 | 0.931 [0.898, 0.954] | -0.000 | 1.000 | 0.931 [0.898, 0.954] |
| synonyms | ig | top_k_jaccard | 158 | 0.815 [0.784, 0.846] | 0.058 | 1.000 | 0.804 [0.770, 0.837] |
| synonyms | lime | cosine | 158 | 0.428 [0.394, 0.463] | 0.181 | 0.431 | 0.986 [0.907, 1.062] |
| synonyms | lime | spearman | 158 | 0.218 [0.189, 0.250] | 0.001 | 0.210 | 1.038 [0.937, 1.146] |
| synonyms | lime | top_k_jaccard | 158 | 0.191 [0.164, 0.219] | 0.058 | 0.197 | 0.960 [0.840, 1.092] |
| synonyms | shap | cosine | 158 | 0.964 [0.951, 0.974] | 0.240 | 1.000 | 0.953 [0.936, 0.966] |
| synonyms | shap | spearman | 158 | 0.937 [0.924, 0.951] | 0.001 | 1.000 | 0.937 [0.924, 0.951] |
| synonyms | shap | top_k_jaccard | 158 | 0.811 [0.781, 0.840] | 0.059 | 1.000 | 0.800 [0.767, 0.830] |

## Results by label

Pairs with human and ChatGPT originals aggregated separately. Values: mean [bootstrap CI] and normalized score (empty when the rerun baseline is less than 0.1 above the random one).

| Transformation | Method | Metric | Human pairs | Human mean [CI] | Human normalized | ChatGPT pairs | ChatGPT mean [CI] | ChatGPT normalized |
|---|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 19 | 0.098 [-0.117, 0.313] | 0.137 | 44 | 0.868 [0.837, 0.893] | 0.691 |
| backtranslation | ig | spearman | 19 | 0.269 [0.128, 0.404] | 0.269 | 44 | 0.687 [0.654, 0.718] | 0.686 |
| backtranslation | ig | top_k_jaccard | 19 | 0.183 [0.102, 0.279] | 0.131 | 44 | 0.411 [0.364, 0.461] | 0.375 |
| backtranslation | lime | cosine | 19 | 0.026 [-0.065, 0.124] | -0.068 | 44 | 0.406 [0.370, 0.444] | 0.968 |
| backtranslation | lime | spearman | 19 | -0.009 [-0.083, 0.057] | -0.028 | 44 | 0.120 [0.093, 0.148] | 0.966 |
| backtranslation | lime | top_k_jaccard | 19 | 0.123 [0.091, 0.160] | 0.328 | 44 | 0.121 [0.101, 0.143] | — |
| backtranslation | shap | cosine | 19 | 0.030 [-0.097, 0.172] | 0.061 | 44 | 0.777 [0.734, 0.816] | 0.647 |
| backtranslation | shap | spearman | 19 | 0.128 [0.013, 0.248] | 0.123 | 44 | 0.613 [0.525, 0.691] | 0.612 |
| backtranslation | shap | top_k_jaccard | 19 | 0.107 [0.063, 0.164] | 0.054 | 44 | 0.378 [0.332, 0.423] | 0.340 |
| paraphrase | ig | cosine | 2 | -0.214 [-0.225, -0.203] | 0.019 | 33 | 0.703 [0.577, 0.778] | 0.364 |
| paraphrase | ig | spearman | 2 | 0.128 [0.087, 0.168] | 0.119 | 33 | 0.422 [0.337, 0.486] | 0.421 |
| paraphrase | ig | top_k_jaccard | 2 | 0.111 [0.000, 0.222] | 0.061 | 33 | 0.230 [0.185, 0.279] | 0.182 |
| paraphrase | lime | cosine | 2 | 0.151 [0.104, 0.198] | 0.139 | 33 | 0.398 [0.355, 0.441] | 0.865 |
| paraphrase | lime | spearman | 2 | 0.055 [0.023, 0.087] | 0.111 | 33 | 0.111 [0.076, 0.146] | 0.722 |
| paraphrase | lime | top_k_jaccard | 2 | 0.117 [0.077, 0.158] | 0.207 | 33 | 0.111 [0.083, 0.142] | — |
| paraphrase | shap | cosine | 2 | 0.135 [-0.128, 0.398] | 0.227 | 33 | 0.641 [0.594, 0.682] | 0.414 |
| paraphrase | shap | spearman | 2 | 0.144 [0.080, 0.209] | 0.156 | 33 | 0.341 [0.238, 0.434] | 0.340 |
| paraphrase | shap | top_k_jaccard | 2 | 0.107 [0.048, 0.167] | 0.054 | 33 | 0.225 [0.195, 0.257] | 0.177 |
| synonyms | ig | cosine | 76 | 0.963 [0.936, 0.985] | 0.949 | 82 | 0.940 [0.884, 0.973] | 0.869 |
| synonyms | ig | spearman | 76 | 0.962 [0.940, 0.980] | 0.962 | 82 | 0.902 [0.843, 0.942] | 0.902 |
| synonyms | ig | top_k_jaccard | 76 | 0.889 [0.841, 0.930] | 0.882 | 82 | 0.747 [0.707, 0.788] | 0.732 |
| synonyms | lime | cosine | 76 | 0.457 [0.393, 0.519] | 0.979 | 82 | 0.401 [0.376, 0.428] | 1.005 |
| synonyms | lime | spearman | 76 | 0.312 [0.261, 0.362] | 1.009 | 82 | 0.132 [0.109, 0.154] | 1.108 |
| synonyms | lime | top_k_jaccard | 76 | 0.268 [0.217, 0.316] | 0.999 | 82 | 0.121 [0.104, 0.138] | — |
| synonyms | shap | cosine | 76 | 0.975 [0.955, 0.993] | 0.972 | 82 | 0.954 [0.943, 0.965] | 0.927 |
| synonyms | shap | spearman | 76 | 0.965 [0.949, 0.981] | 0.965 | 82 | 0.911 [0.890, 0.930] | 0.911 |
| synonyms | shap | top_k_jaccard | 76 | 0.910 [0.869, 0.946] | 0.904 | 82 | 0.720 [0.681, 0.757] | 0.703 |

## Explanation time

| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |
|---|---|---:|---:|---:|---:|
| ig | cuda | 427 | 0.235 | 0.223 | 100.326 |
| lime | cuda | 598 | 1.989 | 1.927 | 1189.605 |
| shap | cuda | 427 | 1.273 | 1.235 | 543.469 |

## Least stable explanation pairs

| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |
|---|---|---:|---:|---:|
| hc3-12285-chatgpt-0-synonyms | ig | -0.903 | 0.500 | 0.000 |
| hc3-6173-chatgpt-0-paraphrase | ig | -0.570 | 0.091 | 0.000 |
| hc3-2826-chatgpt-0-backtranslation | shap | -0.506 | 0.077 | 0.000 |

### hc3-12285-chatgpt-0-synonyms

**Source:** reddit_eli5  
**Question:** Why , when I turn a bowl of cereal or cup of cocoa , do the cereal and marshmallows stay still ( as in they do n't spin with the bowl or cup ) ? Something that 's bugged me since I was little . Please explain like I'm five.

### hc3-6173-chatgpt-0-paraphrase

**Source:** reddit_eli5  
**Question:** Why do many people feel safer when they 're in bed with the blankets pulled up , even though blankets provide no actual protection ? Not a judgement . I totally do this , too . I just do n't understand it . Explain like I'm five.

### hc3-2826-chatgpt-0-backtranslation

**Source:** reddit_eli5  
**Question:** why my pee always smells like Honey Smacks cereal ? And no , I do n't eat any of that cereal ... Explain like I'm five.
