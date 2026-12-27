# News summarization: eight models on the full test sets

This repository holds the results of eight summarization models on complete test sets. Each model has its own folder with its code, scores and generated summaries. No sampled results are used.

![ROUGE-L by dataset](comparison/charts/rougeL_by_dataset.png)

## Datasets

| Dataset | Task | Test examples | Models with complete results |
|---|---|---|---|
| NewsSumm | multi-document, Indian news in English | 2,294 | 8 of 8 |
| CNN/DailyMail | single-document, English | 11,490 | 8 of 8 |
| IndoSum | single-document, Indonesian | 18,774 | 8 of 8 |
| Newsroom | single-document, English | 108,633 | 2 of 8 (BART, LED) |

For the first three datasets, the example ids in every score file were compared with the ids of the complete test set, and all of them match: [comparison/coverage_check.csv](comparison/coverage_check.csv). Newsroom leaves out 229 of its 108,862 test articles because the article or the summary is almost empty. The other Newsroom runs are not finished, so they are not reported.

## Final results

The best score in each column is bold. Precision, recall and all other metrics are in [comparison/README.md](comparison/README.md).

### NewsSumm

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|---|
| PEGASUS | 0.3947 | 0.1344 | 0.2297 | 0.7982 |
| BART | 0.4697 | 0.2709 | 0.3562 | 0.8449 |
| T5 | 0.3709 | 0.2195 | 0.2923 | 0.8181 |
| PRIMERA | 0.4232 | 0.1617 | 0.2517 | 0.8094 |
| LED | 0.4718 | 0.2627 | 0.3421 | 0.8288 |
| BigBird-Pegasus | 0.2190 | 0.0331 | 0.1534 | 0.6885 |
| CoheraText | **0.5069** | **0.2964** | **0.3843** | **0.8519** |
| SAGE-MDS RL (selector v1) | 0.3244 | 0.1894 | 0.2612 | 0.8142 |

### CNN/DailyMail

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|---|
| PEGASUS | 0.3328 | 0.1125 | 0.1965 | 0.7899 |
| BART | **0.4448** | **0.2127** | **0.3094** | **0.8297** |
| T5 | 0.3901 | 0.1778 | 0.2778 | 0.8131 |
| PRIMERA | 0.3471 | 0.1245 | 0.2077 | 0.7956 |
| LED | 0.3634 | 0.1577 | 0.2291 | 0.8027 |
| BigBird-Pegasus | 0.1402 | 0.0159 | 0.1040 | 0.6707 |
| CoheraText | 0.3910 | 0.1745 | 0.2689 | 0.8128 |
| SAGE-MDS RL (selector v1) | 0.3901 | 0.1778 | 0.2778 | 0.8131 |

### IndoSum

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|---|
| PEGASUS | 0.0422 | 0.0103 | 0.0354 | 0.6239 |
| BART | 0.5005 | 0.4129 | 0.4667 | 0.7998 |
| T5 | 0.3705 | 0.2832 | 0.3492 | 0.7268 |
| PRIMERA | 0.0488 | 0.0140 | 0.0403 | 0.6321 |
| LED | **0.5943** | **0.5223** | **0.5625** | **0.8138** |
| BigBird-Pegasus | 0.0041 | 0.0002 | 0.0040 | 0.5526 |
| CoheraText | 0.3314 | 0.2210 | 0.3086 | 0.7204 |
| SAGE-MDS RL (selector v1) | 0.3705 | 0.2832 | 0.3492 | 0.7268 |

### Newsroom

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|---|
| BART | 0.2580 | 0.1095 | 0.1943 | 0.7671 |
| LED | 0.2453 | 0.1587 | 0.2106 | 0.7657 |
| The other six models | not complete | not complete | not complete | not complete |

### What the results show

- **NewsSumm:** CoheraText has the highest score in all four metrics.
- **CNN/DailyMail:** BART is best in all four metrics.
- **IndoSum:** LED is best in all four metrics, followed by BART.
- **SAGE-MDS RL (selector v1)** scores below plain T5 on NewsSumm in all four metrics. On CNN/DailyMail and IndoSum its scores are the T5 scores, because one article leaves nothing to select.

## Models

| Model | Folder | Checkpoint |
|---|---|---|
| PEGASUS | [models/PEGASUS](models/PEGASUS) | google/pegasus-multi_news |
| BART | [models/BART](models/BART) | facebook/bart-large-cnn |
| T5 | [models/T5](models/T5) | google/flan-t5-base |
| PRIMERA | [models/PRIMERA](models/PRIMERA) | allenai/PRIMERA-multinews |
| LED | [models/LED](models/LED) | allenai/led-base-16384 |
| BigBird-Pegasus | [models/BigBird_Pegasus](models/BigBird_Pegasus) | google/bigbird-pegasus-large-arxiv |
| CoheraText | [models/CoheraText](models/CoheraText) | our re-implementation on google/flan-t5-base |
| SAGE-MDS RL (selector v1) | [models/SAGE_MDS_RL](models/SAGE_MDS_RL) | our RL article selector, then google/flan-t5-base |

**SAGE-MDS RL here is selector v1, the first version of our proposed model.** The later three-agent version was not run on the full test sets. Its code and pilot results are in [multi-document-summarization-8-models](https://github.com/santradiparna/multi-document-summarization-8-models).

## Evaluation metrics

| Metric | Meaning |
|---|---|
| ROUGE-1, ROUGE-2, ROUGE-L | word, word-pair and longest-sequence overlap with the human summary: precision, recall and F1 |
| BERTScore | similarity of meaning to the human summary: precision, recall and F1 |
| Coverage | share of the human summary's distinct words that the summary uses |
| Copy rate | share of the summary's four-word sequences that occur in the source |
| Repetition | share of repeated sentences |
| Words | average summary length |
| Combined score (`reward`) | 0.30 ROUGE-1 + 0.20 ROUGE-2 + 0.25 ROUGE-L + 0.15 BERTScore + 0.10 coverage - 0.05 copy rate - 0.05 repetition, with F1 values |

When an example has several human summaries, the one with the best F1 counts. BERTScore uses `distilbert-base-uncased`, and `bert-base-multilingual-cased` for IndoSum, so IndoSum values cannot be compared with the other datasets.

## Repository structure

```
├── models/
│   ├── <model>/                    one folder per model
│   │   ├── README.md               settings and all scores of this model
│   │   ├── <model>.py              code of this model
│   │   ├── newssumm/               metrics.csv, per_example_scores.csv.gz, summaries.jsonl.gz
│   │   ├── cnn_dailymail/          same files
│   │   ├── indosum/                same files
│   │   └── newsroom/               metrics.csv (BART and LED only)
│   └── core/                       data loading, generation and metrics shared by the model files
├── comparison/
│   ├── README.md                   all comparison tables and charts
│   ├── <dataset>.csv               every metric of every model
│   ├── coheratext_vs_each_model.csv    differences with 95% bootstrap intervals
│   ├── coverage_check.csv          check that the complete test sets were scored
│   └── charts/
├── evaluation_code/                scripts and notebooks used for the full runs
└── requirements.txt
```

`evaluation_code/full_eval.py` and `sample_eval.py` produced the scores of the seven models other than CoheraText. The name `sample_eval.py` comes from its growing rounds; the last round is the full test set. The files in `models/` are the same models in separate files.

## Limitations

- CoheraText was trained on NewsSumm. The six published models were not, so part of the difference on NewsSumm comes from training.
- CoheraText is our re-implementation of the paper, not the authors' model. Its BERTScore precision and recall were not saved, only F1.
- NewsSumm clusters were built automatically and were not checked by people.
- A few summaries are empty and count as 0: at most 33 of 18,774 for one model on one dataset (see `coverage_check.csv`).
- For Newsroom, only the averages reported by the runs (Kaggle for LED, Colab for BART) are included, not the scores of every example.
- The dataset articles are not included because the datasets have their own licences.
