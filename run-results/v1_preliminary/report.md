# Experiment report: xai-invariance

## Pair filtering

| Measure | Value |
|---|---:|
| Input pairs | 600 |
| Valid transformations | 600 |
| Accepted pairs | 308 |
| Rejected after detector decision change | 33 |

| Transformation | Pairs | Accepted | Accepted human | Accepted ChatGPT | Transformation rejected | Length ratio | SBERT | NLI | Decision changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| backtranslation | 200 | 99 | 39 | 60 | 0 | 3 | 8 | 78 | 12 |
| paraphrase | 200 | 62 | 6 | 56 | 0 | 21 | 35 | 61 | 21 |
| synonyms | 200 | 147 | 67 | 80 | 0 | 0 | 1 | 52 | 0 |

## Transformation impact

| Measure | Value |
|---|---:|
| Changed words (synonyms) | 331 / 19583 |
| Changed-word rate | 0.017 |
| Median pair-level changed-word rate | 0.017 |
| Mean absolute change in p_chatgpt | 0.153 |
| Median absolute change in p_chatgpt | 0.000 |
| Maximum absolute change in p_chatgpt | 0.999 |

## Detector decisions

| Text version | Human (0) | ChatGPT (1) |
|---|---:|---:|
| Original | 300 | 300 |
| Transformed | 211 | 389 |

## Invariance metrics

| Transformation | Method | Pairs | Alignment coverage | Spearman mean | Spearman median | Top-k Jaccard mean | Top-k Jaccard median |
|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | 99 | 0.981 | 0.501 | 0.618 | 0.324 | 0.333 |
| backtranslation | lime | 99 | 0.981 | 0.067 | 0.081 | 0.130 | 0.125 |
| backtranslation | shap | 99 | 0.981 | 0.404 | 0.400 | 0.286 | 0.263 |
| paraphrase | ig | 62 | 0.854 | 0.418 | 0.459 | 0.237 | 0.220 |
| paraphrase | lime | 62 | 0.854 | 0.119 | 0.092 | 0.115 | 0.106 |
| paraphrase | shap | 62 | 0.854 | 0.342 | 0.316 | 0.205 | 0.200 |
| synonyms | ig | 147 | 1.000 | 0.914 | 0.981 | 0.768 | 0.800 |
| synonyms | lime | 147 | 1.000 | 0.214 | 0.167 | 0.215 | 0.167 |
| synonyms | shap | 147 | 1.000 | 0.916 | 0.957 | 0.755 | 0.765 |

## Ranking of XAI methods

Methods ranked by mean spearman within each transformation, rank averaged over transformations. Values: mean [bootstrap CI].

| Rank | Method | Mean rank | backtranslation | paraphrase | synonyms |
|---:|---|---:|---:|---:|---:|
| 1 | ig | 1.33 | 0.501 [0.440, 0.560] | 0.418 [0.356, 0.477] | 0.914 [0.880, 0.939] |
| 2 | shap | 1.67 | 0.404 [0.334, 0.472] | 0.342 [0.274, 0.409] | 0.916 [0.899, 0.933] |
| 3 | lime | 3.00 | 0.067 [0.040, 0.092] | 0.119 [0.092, 0.145] | 0.214 [0.183, 0.244] |

## Results with baselines

Normalized = (mean - random) / (rerun - random). It is left empty when the rerun baseline is less than 0.1 above the random one.

| Transformation | Method | Metric | Pairs | Mean [CI] | Random | Rerun | Normalized [CI] |
|---|---|---|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 99 | 0.554 [0.445, 0.645] | 0.325 | 1.000 | 0.339 [0.262, 0.416] |
| backtranslation | ig | spearman | 99 | 0.501 [0.440, 0.560] | 0.002 | 1.000 | 0.500 [0.439, 0.558] |
| backtranslation | ig | top_k_jaccard | 99 | 0.324 [0.287, 0.362] | 0.059 | 1.000 | 0.282 [0.242, 0.323] |
| backtranslation | lime | cosine | 99 | 0.248 [0.197, 0.296] | 0.185 | 0.448 | 0.238 [0.125, 0.374] |
| backtranslation | lime | spearman | 99 | 0.067 [0.040, 0.092] | 0.000 | 0.206 | 0.325 [0.188, 0.472] |
| backtranslation | lime | top_k_jaccard | 99 | 0.130 [0.115, 0.145] | 0.059 | 0.195 | 0.520 [0.398, 0.656] |
| backtranslation | shap | cosine | 99 | 0.484 [0.405, 0.562] | 0.217 | 1.000 | 0.342 [0.267, 0.419] |
| backtranslation | shap | spearman | 99 | 0.404 [0.334, 0.472] | 0.002 | 1.000 | 0.403 [0.332, 0.470] |
| backtranslation | shap | top_k_jaccard | 99 | 0.286 [0.251, 0.322] | 0.059 | 1.000 | 0.242 [0.204, 0.280] |
| paraphrase | ig | cosine | 62 | 0.629 [0.530, 0.723] | 0.465 | 1.000 | 0.307 [0.230, 0.401] |
| paraphrase | ig | spearman | 62 | 0.418 [0.356, 0.477] | 0.002 | 1.000 | 0.417 [0.355, 0.476] |
| paraphrase | ig | top_k_jaccard | 62 | 0.237 [0.203, 0.277] | 0.057 | 1.000 | 0.191 [0.155, 0.233] |
| paraphrase | lime | cosine | 62 | 0.366 [0.337, 0.398] | 0.270 | 0.396 | 0.761 [0.545, 1.076] |
| paraphrase | lime | spearman | 62 | 0.119 [0.092, 0.145] | 0.000 | 0.145 | 0.821 [0.579, 1.157] |
| paraphrase | lime | top_k_jaccard | 62 | 0.115 [0.097, 0.136] | 0.058 | 0.121 | — |
| paraphrase | shap | cosine | 62 | 0.585 [0.530, 0.636] | 0.340 | 1.000 | 0.371 [0.316, 0.433] |
| paraphrase | shap | spearman | 62 | 0.342 [0.274, 0.409] | 0.001 | 1.000 | 0.341 [0.273, 0.409] |
| paraphrase | shap | top_k_jaccard | 62 | 0.205 [0.177, 0.233] | 0.058 | 1.000 | 0.157 [0.127, 0.186] |
| synonyms | ig | cosine | 147 | 0.949 [0.919, 0.971] | 0.431 | 1.000 | 0.910 [0.860, 0.949] |
| synonyms | ig | spearman | 147 | 0.914 [0.880, 0.939] | -0.001 | 1.000 | 0.914 [0.881, 0.939] |
| synonyms | ig | top_k_jaccard | 147 | 0.768 [0.729, 0.806] | 0.058 | 1.000 | 0.754 [0.712, 0.794] |
| synonyms | lime | cosine | 147 | 0.448 [0.416, 0.481] | 0.191 | 0.448 | 1.001 [0.936, 1.075] |
| synonyms | lime | spearman | 147 | 0.214 [0.183, 0.244] | 0.001 | 0.218 | 0.981 [0.888, 1.093] |
| synonyms | lime | top_k_jaccard | 147 | 0.215 [0.189, 0.242] | 0.058 | 0.200 | 1.106 [0.974, 1.262] |
| synonyms | shap | cosine | 147 | 0.959 [0.948, 0.968] | 0.253 | 1.000 | 0.945 [0.929, 0.958] |
| synonyms | shap | spearman | 147 | 0.916 [0.899, 0.933] | 0.001 | 1.000 | 0.916 [0.899, 0.933] |
| synonyms | shap | top_k_jaccard | 147 | 0.755 [0.721, 0.793] | 0.059 | 1.000 | 0.740 [0.703, 0.780] |

## Results by label

Pairs with human and ChatGPT originals aggregated separately. Values: mean [bootstrap CI] and normalized score (empty when the rerun baseline is less than 0.1 above the random one).

| Transformation | Method | Metric | Human pairs | Human mean [CI] | Human normalized | ChatGPT pairs | ChatGPT mean [CI] | ChatGPT normalized |
|---|---|---|---:|---:|---:|---:|---:|---:|
| backtranslation | ig | cosine | 39 | 0.081 [-0.058, 0.229] | 0.121 | 60 | 0.861 [0.834, 0.884] | 0.680 |
| backtranslation | ig | spearman | 39 | 0.236 [0.130, 0.338] | 0.235 | 60 | 0.673 [0.643, 0.701] | 0.672 |
| backtranslation | ig | top_k_jaccard | 39 | 0.178 [0.132, 0.230] | 0.126 | 60 | 0.418 [0.378, 0.459] | 0.383 |
| backtranslation | lime | cosine | 39 | 0.012 [-0.050, 0.083] | -0.033 | 60 | 0.401 [0.369, 0.432] | 0.965 |
| backtranslation | lime | spearman | 39 | -0.011 [-0.058, 0.034] | -0.039 | 60 | 0.118 [0.094, 0.142] | 0.967 |
| backtranslation | lime | top_k_jaccard | 39 | 0.140 [0.116, 0.163] | 0.337 | 60 | 0.123 [0.107, 0.140] | — |
| backtranslation | shap | cosine | 39 | 0.064 [-0.022, 0.167] | 0.083 | 60 | 0.758 [0.716, 0.795] | 0.615 |
| backtranslation | shap | spearman | 39 | 0.138 [0.047, 0.229] | 0.134 | 60 | 0.577 [0.487, 0.652] | 0.577 |
| backtranslation | shap | top_k_jaccard | 39 | 0.173 [0.125, 0.230] | 0.120 | 60 | 0.360 [0.322, 0.400] | 0.321 |
| paraphrase | ig | cosine | 6 | -0.324 [-0.460, -0.206] | -0.014 | 56 | 0.731 [0.663, 0.781] | 0.406 |
| paraphrase | ig | spearman | 6 | -0.021 [-0.169, 0.111] | -0.034 | 56 | 0.465 [0.418, 0.507] | 0.465 |
| paraphrase | ig | top_k_jaccard | 6 | 0.074 [0.013, 0.148] | 0.024 | 56 | 0.254 [0.222, 0.289] | 0.208 |
| paraphrase | lime | cosine | 6 | 0.217 [0.136, 0.321] | 0.298 | 56 | 0.382 [0.355, 0.409] | — |
| paraphrase | lime | spearman | 6 | 0.126 [0.064, 0.188] | 0.326 | 56 | 0.118 [0.090, 0.150] | 0.994 |
| paraphrase | lime | top_k_jaccard | 6 | 0.127 [0.059, 0.196] | 0.306 | 56 | 0.114 [0.094, 0.138] | — |
| paraphrase | shap | cosine | 6 | 0.145 [-0.041, 0.316] | 0.174 | 56 | 0.632 [0.594, 0.671] | 0.406 |
| paraphrase | shap | spearman | 6 | 0.229 [0.140, 0.325] | 0.228 | 56 | 0.354 [0.279, 0.431] | 0.353 |
| paraphrase | shap | top_k_jaccard | 6 | 0.098 [0.024, 0.178] | 0.042 | 56 | 0.217 [0.188, 0.245] | 0.169 |
| synonyms | ig | cosine | 67 | 0.965 [0.935, 0.986] | 0.951 | 80 | 0.935 [0.877, 0.968] | 0.855 |
| synonyms | ig | spearman | 67 | 0.954 [0.926, 0.974] | 0.954 | 80 | 0.881 [0.826, 0.922] | 0.881 |
| synonyms | ig | top_k_jaccard | 67 | 0.864 [0.813, 0.912] | 0.855 | 80 | 0.688 [0.640, 0.733] | 0.669 |
| synonyms | lime | cosine | 67 | 0.482 [0.423, 0.542] | 1.006 | 80 | 0.420 [0.393, 0.445] | 0.989 |
| synonyms | lime | spearman | 67 | 0.313 [0.260, 0.362] | 0.994 | 80 | 0.132 [0.111, 0.153] | 0.957 |
| synonyms | lime | top_k_jaccard | 67 | 0.281 [0.228, 0.327] | 1.031 | 80 | 0.160 [0.139, 0.181] | — |
| synonyms | shap | cosine | 67 | 0.983 [0.972, 0.992] | 0.982 | 80 | 0.938 [0.922, 0.952] | 0.899 |
| synonyms | shap | spearman | 67 | 0.965 [0.950, 0.976] | 0.965 | 80 | 0.875 [0.845, 0.902] | 0.875 |
| synonyms | shap | top_k_jaccard | 67 | 0.881 [0.839, 0.920] | 0.874 | 80 | 0.649 [0.605, 0.696] | 0.627 |

## Explanation time

| Method | Device | Explanations | Mean [s] | Median [s] | Total [s] |
|---|---|---:|---:|---:|---:|
| ig | cuda | 483 | 0.189 | 0.184 | 91.477 |
| lime | cuda | 658 | 1.741 | 1.714 | 1145.281 |
| shap | cuda | 483 | 0.997 | 0.987 | 481.336 |

## Least stable explanation pairs

| Pair ID | Method | Spearman | Top-k Jaccard | Absolute change in p_chatgpt |
|---|---|---:|---:|---:|
| hc3-12285-chatgpt-0-synonyms | ig | -0.871 | 0.385 | 0.000 |
| hc3-6173-chatgpt-0-paraphrase | ig | -0.570 | 0.091 | 0.000 |
| hc3-15389-human-0-backtranslation | shap | -0.536 | 0.263 | 0.000 |

### hc3-12285-chatgpt-0-synonyms

**Source:** reddit_eli5  
**Question:** Why , when I turn a bowl of cereal or cup of cocoa , do the cereal and marshmallows stay still ( as in they do n't spin with the bowl or cup ) ? Something that 's bugged me since I was little . Please explain like I'm five.

### hc3-6173-chatgpt-0-paraphrase

**Source:** reddit_eli5  
**Question:** Why do many people feel safer when they 're in bed with the blankets pulled up , even though blankets provide no actual protection ? Not a judgement . I totally do this , too . I just do n't understand it . Explain like I'm five.

### hc3-15389-human-0-backtranslation

**Source:** reddit_eli5  
**Question:** How do refrigerators work ? How does the cooling process work ? What 's going on at the back in that little tank ? Explain like I'm five.
