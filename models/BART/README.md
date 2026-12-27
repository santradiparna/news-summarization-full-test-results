# BART

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | facebook/bart-large-cnn |
| Input limit | 1,024 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [bart.py](bart.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.6123 | 0.4080 | 0.4697 |
| ROUGE-2 | 0.3613 | 0.2366 | 0.2709 |
| ROUGE-L | 0.4671 | 0.3126 | 0.3562 |
| BERTScore | 0.8670 | 0.8252 | 0.8449 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.2803 | 0.8276 | 0.0000 | 54.2 | 0.3975 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4136 | 0.5081 | 0.4448 |
| ROUGE-2 | 0.1980 | 0.2432 | 0.2127 |
| ROUGE-L | 0.2868 | 0.3548 | 0.3094 |
| BERTScore | 0.8209 | 0.8395 | 0.8297 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4970 | 0.6839 | 0.0000 | 61.8 | 0.3933 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.6963 | 0.3981 | 0.5005 |
| ROUGE-2 | 0.5799 | 0.3270 | 0.4129 |
| ROUGE-L | 0.6497 | 0.3711 | 0.4667 |
| BERTScore | 0.8370 | 0.7666 | 0.7998 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4414 | 0.8181 | 0.0000 | 36.0 | 0.4726 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)

## Newsroom (108,633 test examples)

| ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|
| 0.2580 | 0.1095 | 0.1943 | 0.7671 |

These averages come from the run log. The scores of every example are not in this repository yet.
