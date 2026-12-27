# T5

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | google/flan-t5-base |
| Input limit | 1,024 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [t5.py](t5.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.6303 | 0.3039 | 0.3709 |
| ROUGE-2 | 0.3853 | 0.1812 | 0.2195 |
| ROUGE-L | 0.5109 | 0.2404 | 0.2923 |
| BERTScore | 0.8579 | 0.7843 | 0.8181 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.2089 | 0.8703 | 0.0019 | 39.2 | 0.3282 |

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

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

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

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)
