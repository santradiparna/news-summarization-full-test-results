# SAGE-MDS RL (selector v1)

**Read this first.** These are the results of selector v1, the first version of our proposed model. The later three-agent version was not run on the full test sets, so it has no results here.

- On CNN/DailyMail and IndoSum every example has one article, so there is nothing to select. The selector was not run there: the scores are the T5 scores, and the summaries are in [../T5](../T5).
- On NewsSumm the selector keeps only the first article in 99.1% of the clusters, so this is close to "T5 on the first article".

`policy.npz` holds the trained selector and `training.json` its training settings.

| Setting | Value |
|---|---|
| Checkpoint | RL article selector trained by us, then google/flan-t5-base |
| Input limit | 1,024 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [sage_mds_rl.py](sage_mds_rl.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.6933 | 0.2348 | 0.3244 |
| ROUGE-2 | 0.4294 | 0.1363 | 0.1894 |
| ROUGE-L | 0.5732 | 0.1885 | 0.2612 |
| BERTScore | 0.8718 | 0.7656 | 0.8142 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.1566 | 0.6314 | 0.0007 | 25.3 | 0.3067 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4118 | 0.4103 | 0.3901 |
| ROUGE-2 | 0.1869 | 0.1875 | 0.1778 |
| ROUGE-L | 0.2946 | 0.2918 | 0.2778 |
| BERTScore | 0.8172 | 0.8103 | 0.8131 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4016 | 0.6936 | 0.0103 | 51.8 | 0.3490 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries (same as T5)](../T5/cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.5423 | 0.2944 | 0.3705 |
| ROUGE-2 | 0.4133 | 0.2250 | 0.2832 |
| ROUGE-L | 0.5106 | 0.2775 | 0.3492 |
| BERTScore | 0.7579 | 0.7001 | 0.7268 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.3162 | 0.4657 | 0.0155 | 36.7 | 0.3717 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries (same as T5)](../T5/indosum/summaries.jsonl.gz)
