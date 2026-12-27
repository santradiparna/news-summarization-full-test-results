# CoheraText

CoheraText is the model of M. Motghare, M. Agarwal, A. Agrawal, "Summarizing India's News: IndoSumm and CoheraText for Multi-Document Abstractive Summarization", IETE Technical Review, 2026, https://doi.org/10.1080/02564602.2026.2703143. We found no published weights, so this is our own re-implementation, trained on 1,000 NewsSumm clusters.

- BERTScore precision and recall were not saved in this run, only F1.
- The trained weights (67 MB) are not included.
- What differs from the paper is listed under "CoheraText: differences from the paper" in the [pilot repository](https://github.com/santradiparna/multi-document-summarization-8-models).

| Setting | Value |
|---|---|
| Checkpoint | trained by us on top of google/flan-t5-base |
| Input limit | up to 5 documents of 384 tokens |
| Decoding | 2 beams, at most 128 new tokens |
| Code | [coheratext.py](coheratext.py) |

## NewsSumm (2,294 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.5728 | 0.4897 | 0.5069 |
| ROUGE-2 | 0.3365 | 0.2935 | 0.2964 |
| ROUGE-L | 0.4327 | 0.3796 | 0.3843 |
| BERTScore | not saved | not saved | 0.8519 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.3285 | 0.8071 | 0.0129 | 76.1 | 0.4271 |

Files: [averages](newssumm/metrics.csv), [scores of every example](newssumm/per_example_scores.csv.gz), [summaries](newssumm/summaries.jsonl.gz)

## CNN/DailyMail (11,490 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.3371 | 0.5106 | 0.3910 |
| ROUGE-2 | 0.1505 | 0.2287 | 0.1745 |
| ROUGE-L | 0.2312 | 0.3530 | 0.2689 |
| BERTScore | not saved | not saved | 0.8128 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.4873 | 0.7741 | 0.0154 | 76.6 | 0.3506 |

Files: [averages](cnn_dailymail/metrics.csv), [scores of every example](cnn_dailymail/per_example_scores.csv.gz), [summaries](cnn_dailymail/summaries.jsonl.gz)

## IndoSum (18,774 test examples)

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4008 | 0.2918 | 0.3314 |
| ROUGE-2 | 0.2722 | 0.1912 | 0.2210 |
| ROUGE-L | 0.3737 | 0.2713 | 0.3086 |
| BERTScore | not saved | not saved | 0.7204 |

| Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|
| 0.3029 | 0.2584 | 0.0217 | 55.1 | 0.3451 |

Files: [averages](indosum/metrics.csv), [scores of every example](indosum/per_example_scores.csv.gz), [summaries](indosum/summaries.jsonl.gz)
