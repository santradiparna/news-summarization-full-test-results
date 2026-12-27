# PRIMERA

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | allenai/PRIMERA-multinews |
| Input limit | 4,096 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [primera.py](primera.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4373 | 0.4364 | 0.4232 |
| ROUGE-2 | 0.1649 | 0.1747 | 0.1617 |
| ROUGE-L | 0.2528 | 0.2726 | 0.2517 |
| BERTScore | 0.8037 | 0.8159 | 0.8094 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.2934 | 0.2173 | 0.0000 | 98.3 | 0.3621 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.2712 | 0.5244 | 0.3471 |
| ROUGE-2 | 0.0971 | 0.1892 | 0.1245 |
| ROUGE-L | 0.1613 | 0.3175 | 0.2077 |
| BERTScore | 0.7691 | 0.8247 | 0.7956 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4923 | 0.3278 | 0.0000 | 97.7 | 0.3331 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.0396 | 0.0650 | 0.0488 |
| ROUGE-2 | 0.0114 | 0.0186 | 0.0140 |
| ROUGE-L | 0.0327 | 0.0539 | 0.0403 |
| BERTScore | 0.6290 | 0.6354 | 0.6321 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.0658 | 0.0025 | 0.0000 | 99.3 | 0.1288 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)
