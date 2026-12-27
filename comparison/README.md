# Full-test comparison

Every score is the average over the complete test set. Datasets are never averaged together. The best F1 in each column is bold.

![ROUGE-L by dataset](charts/rougeL_by_dataset.png)

## NewsSumm (2,294 examples)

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

![NewsSumm F1 scores](charts/newssumm.png)

Precision and recall:

| Model | R-1 P | R-1 R | R-2 P | R-2 R | R-L P | R-L R | BERTScore P | BERTScore R |
|---|---|---|---|---|---|---|---|---|
| PEGASUS | 0.4028 | 0.4113 | 0.1350 | 0.1467 | 0.2273 | 0.2512 | 0.7929 | 0.8043 |
| BART | 0.6123 | 0.4080 | 0.3613 | 0.2366 | 0.4671 | 0.3126 | 0.8670 | 0.8252 |
| T5 | 0.6303 | 0.3039 | 0.3853 | 0.1812 | 0.5109 | 0.2404 | 0.8579 | 0.7843 |
| PRIMERA | 0.4373 | 0.4364 | 0.1649 | 0.1747 | 0.2528 | 0.2726 | 0.8037 | 0.8159 |
| LED | 0.4847 | 0.4983 | 0.2659 | 0.2911 | 0.3451 | 0.3762 | 0.8247 | 0.8348 |
| BigBird-Pegasus | 0.2606 | 0.2094 | 0.0411 | 0.0329 | 0.1794 | 0.1509 | 0.6898 | 0.6885 |
| CoheraText | 0.5728 | 0.4897 | 0.3365 | 0.2935 | 0.4327 | 0.3796 | not saved | not saved |
| SAGE-MDS RL (selector v1) | 0.6933 | 0.2348 | 0.4294 | 0.1363 | 0.5732 | 0.1885 | 0.8718 | 0.7656 |

Other metrics:

| Model | Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|---|
| PEGASUS | 0.2746 | 0.1641 | 0.0006 | 101.2 | 0.3417 |
| BART | 0.2803 | 0.8276 | 0.0000 | 54.2 | 0.3975 |
| T5 | 0.2089 | 0.8703 | 0.0019 | 39.2 | 0.3282 |
| PRIMERA | 0.2934 | 0.2173 | 0.0000 | 98.3 | 0.3621 |
| LED | 0.3348 | 0.8820 | 0.0122 | 90.9 | 0.3927 |
| BigBird-Pegasus | 0.1030 | 0.0155 | 0.0109 | 95.2 | 0.2229 |
| CoheraText | 0.3285 | 0.8071 | 0.0129 | 76.1 | 0.4271 |
| SAGE-MDS RL (selector v1) | 0.1566 | 0.6314 | 0.0007 | 25.3 | 0.3067 |

## CNN/DailyMail (11,490 examples)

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

![CNN/DailyMail F1 scores](charts/cnn_dailymail.png)

Precision and recall:

| Model | R-1 P | R-1 R | R-2 P | R-2 R | R-L P | R-L R | BERTScore P | BERTScore R |
|---|---|---|---|---|---|---|---|---|
| PEGASUS | 0.2570 | 0.5128 | 0.0868 | 0.1745 | 0.1507 | 0.3072 | 0.7635 | 0.8187 |
| BART | 0.4136 | 0.5081 | 0.1980 | 0.2432 | 0.2868 | 0.3548 | 0.8209 | 0.8395 |
| T5 | 0.4118 | 0.4103 | 0.1869 | 0.1875 | 0.2946 | 0.2918 | 0.8172 | 0.8103 |
| PRIMERA | 0.2712 | 0.5244 | 0.0971 | 0.1892 | 0.1613 | 0.3175 | 0.7691 | 0.8247 |
| LED | 0.2805 | 0.5664 | 0.1205 | 0.2497 | 0.1760 | 0.3619 | 0.7777 | 0.8303 |
| BigBird-Pegasus | 0.1462 | 0.1731 | 0.0169 | 0.0196 | 0.1074 | 0.1304 | 0.6635 | 0.6795 |
| CoheraText | 0.3371 | 0.5106 | 0.1505 | 0.2287 | 0.2312 | 0.3530 | not saved | not saved |
| SAGE-MDS RL (selector v1) | 0.4118 | 0.4103 | 0.1869 | 0.1875 | 0.2946 | 0.2918 | 0.8172 | 0.8103 |

Other metrics:

| Model | Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|---|
| PEGASUS | 0.4766 | 0.2719 | 0.0004 | 99.9 | 0.3240 |
| BART | 0.4970 | 0.6839 | 0.0000 | 61.8 | 0.3933 |
| T5 | 0.4016 | 0.6936 | 0.0103 | 51.8 | 0.3490 |
| PRIMERA | 0.4923 | 0.3278 | 0.0000 | 97.7 | 0.3331 |
| LED | 0.5342 | 0.9835 | 0.0080 | 100.1 | 0.3221 |
| BigBird-Pegasus | 0.1415 | 0.0206 | 0.0160 | 79.8 | 0.1842 |
| CoheraText | 0.4873 | 0.7741 | 0.0154 | 76.6 | 0.3506 |
| SAGE-MDS RL (selector v1) | 0.4016 | 0.6936 | 0.0103 | 51.8 | 0.3490 |

## IndoSum (18,774 examples)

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

![IndoSum F1 scores](charts/indosum.png)

Precision and recall:

| Model | R-1 P | R-1 R | R-2 P | R-2 R | R-L P | R-L R | BERTScore P | BERTScore R |
|---|---|---|---|---|---|---|---|---|
| PEGASUS | 0.0339 | 0.0569 | 0.0082 | 0.0138 | 0.0284 | 0.0478 | 0.6199 | 0.6283 |
| BART | 0.6963 | 0.3981 | 0.5799 | 0.3270 | 0.6497 | 0.3711 | 0.8370 | 0.7666 |
| T5 | 0.5423 | 0.2944 | 0.4133 | 0.2250 | 0.5106 | 0.2775 | 0.7579 | 0.7001 |
| PRIMERA | 0.0396 | 0.0650 | 0.0114 | 0.0186 | 0.0327 | 0.0539 | 0.6290 | 0.6354 |
| LED | 0.6483 | 0.5526 | 0.5689 | 0.4856 | 0.6134 | 0.5232 | 0.8220 | 0.8063 |
| BigBird-Pegasus | 0.0037 | 0.0051 | 0.0001 | 0.0002 | 0.0035 | 0.0050 | 0.5433 | 0.5628 |
| CoheraText | 0.4008 | 0.2918 | 0.2722 | 0.1912 | 0.3737 | 0.2713 | not saved | not saved |
| SAGE-MDS RL (selector v1) | 0.5423 | 0.2944 | 0.4133 | 0.2250 | 0.5106 | 0.2775 | 0.7579 | 0.7001 |

Other metrics:

| Model | Coverage | Copy rate | Repetition | Words | Combined score |
|---|---|---|---|---|---|
| PEGASUS | 0.0571 | 0.0009 | 0.0009 | 97.3 | 0.1228 |
| BART | 0.4414 | 0.8181 | 0.0000 | 36.0 | 0.4726 |
| T5 | 0.3162 | 0.4657 | 0.0155 | 36.7 | 0.3717 |
| PRIMERA | 0.0658 | 0.0025 | 0.0000 | 99.3 | 0.1288 |
| LED | 0.5787 | 0.9623 | 0.0013 | 58.2 | 0.5551 |
| BigBird-Pegasus | 0.0048 | 0.0000 | 0.0059 | 98.3 | 0.0853 |
| CoheraText | 0.3029 | 0.2584 | 0.0217 | 55.1 | 0.3451 |
| SAGE-MDS RL (selector v1) | 0.3162 | 0.4657 | 0.0155 | 36.7 | 0.3717 |

## Newsroom (108,633 examples)

Only BART and LED have finished the complete test set.

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 |
|---|---|---|---|---|
| BART | 0.2580 | 0.1095 | 0.1943 | 0.7671 |
| LED | 0.2453 | 0.1587 | 0.2106 | 0.7657 |
| The other six models | not complete | not complete | not complete | not complete |
