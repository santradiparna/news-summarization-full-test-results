# LED

Published checkpoint, used without further training.

| Setting | Value |
|---|---|
| Checkpoint | allenai/led-base-16384 |
| Input limit | 4,096 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [led.py](led.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4847 | 0.4983 | 0.4718 |
| ROUGE-2 | 0.2659 | 0.2911 | 0.2627 |
| ROUGE-L | 0.3451 | 0.3762 | 0.3421 |
| BERTScore | 0.8247 | 0.8348 | 0.8288 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.3348 | 0.8820 | 0.0122 | 90.9 | 0.3927 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.2805 | 0.5664 | 0.3634 |
| ROUGE-2 | 0.1205 | 0.2497 | 0.1577 |
| ROUGE-L | 0.1760 | 0.3619 | 0.2291 |
| BERTScore | 0.7777 | 0.8303 | 0.8027 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.5342 | 0.9835 | 0.0080 | 100.1 | 0.3221 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.6483 | 0.5526 | 0.5943 |
| ROUGE-2 | 0.5689 | 0.4856 | 0.5223 |
| ROUGE-L | 0.6134 | 0.5232 | 0.5625 |
| BERTScore | 0.8220 | 0.8063 | 0.8138 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.5787 | 0.9623 | 0.0013 | 58.2 | 0.5551 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)

## Newsroom (108,633 test examples)

| ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|
| 0.2453 | 0.1587 | 0.2106 | 0.7657 |

These averages come from the run log. The scores of every example are not in this repository yet.
