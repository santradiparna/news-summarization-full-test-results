# PEGASUS

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | google/pegasus-multi_news |
| Input limit | 1,024 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [pegasus.py](pegasus.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4028 | 0.4113 | 0.3947 |
| ROUGE-2 | 0.1350 | 0.1467 | 0.1344 |
| ROUGE-L | 0.2273 | 0.2512 | 0.2297 |
| BERTScore | 0.7929 | 0.8043 | 0.7982 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.2746 | 0.1641 | 0.0006 | 101.2 | 0.3417 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.2570 | 0.5128 | 0.3328 |
| ROUGE-2 | 0.0868 | 0.1745 | 0.1125 |
| ROUGE-L | 0.1507 | 0.3072 | 0.1965 |
| BERTScore | 0.7635 | 0.8187 | 0.7899 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4766 | 0.2719 | 0.0004 | 99.9 | 0.3240 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.0339 | 0.0569 | 0.0422 |
| ROUGE-2 | 0.0082 | 0.0138 | 0.0103 |
| ROUGE-L | 0.0284 | 0.0478 | 0.0354 |
| BERTScore | 0.6199 | 0.6283 | 0.6239 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.0571 | 0.0009 | 0.0009 | 97.3 | 0.1228 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)
