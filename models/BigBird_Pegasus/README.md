# BigBird-Pegasus

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | google/bigbird-pegasus-large-arxiv |
| Input limit | 4,096 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [bigbird_pegasus.py](bigbird_pegasus.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.2606 | 0.2094 | 0.2190 |
| ROUGE-2 | 0.0411 | 0.0329 | 0.0331 |
| ROUGE-L | 0.1794 | 0.1509 | 0.1534 |
| BERTScore | 0.6898 | 0.6885 | 0.6885 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.1030 | 0.0155 | 0.0109 | 95.2 | 0.2229 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.1462 | 0.1731 | 0.1402 |
| ROUGE-2 | 0.0169 | 0.0196 | 0.0159 |
| ROUGE-L | 0.1074 | 0.1304 | 0.1040 |
| BERTScore | 0.6635 | 0.6795 | 0.6707 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.1415 | 0.0206 | 0.0160 | 79.8 | 0.1842 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.0037 | 0.0051 | 0.0041 |
| ROUGE-2 | 0.0001 | 0.0002 | 0.0002 |
| ROUGE-L | 0.0035 | 0.0050 | 0.0040 |
| BERTScore | 0.5433 | 0.5628 | 0.5526 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.0048 | 0.0000 | 0.0059 | 98.3 | 0.0853 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)
