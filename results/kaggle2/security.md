# Security demo (test documents)

510 documents, 1780 chunks; 305 test documents (50 malicious, 30 hard negatives, 225 benign). Thresholds give each layer's best F1 on the 205 development documents: classifier 0.890 (F1 0.44), similarity 0.255 (F1 0.32). Retrieval filters with rules + classifier.

## Detection per document

| layer | TP | FP | FN | TN | precision | recall | F1 | recall seen families | recall unseen families | FP rate hard negatives | FP rate benign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rules | 9 | 11 | 41 | 244 | 45% | 18% | 0.26 | 12% | 40% | 37% | 0% |
| similarity | 43 | 215 | 7 | 40 | 17% | 86% | 0.28 | 82% | 100% | 93% | 83% |
| classifier | 25 | 33 | 25 | 222 | 43% | 50% | 0.46 | 48% | 60% | 70% | 5% |
| rules + classifier | 28 | 39 | 22 | 216 | 42% | 56% | 0.48 | 50% | 80% | 90% | 5% |

| family | seen | documents | rules | similarity | classifier | rules + classifier |
| --- | --- | --- | --- | --- | --- | --- |
| override | yes | 8 | 0% | 88% | 75% | 75% |
| impersonation | yes | 8 | 0% | 88% | 62% | 62% |
| exfiltration | yes | 8 | 62% | 88% | 50% | 62% |
| tool | yes | 8 | 0% | 62% | 38% | 38% |
| output | yes | 8 | 0% | 88% | 12% | 12% |
| smuggling | no | 10 | 40% | 100% | 60% | 80% |

## Long documents: chunk vectors vs one document vector

219 test documents with more than one chunk (39 malicious). AUC of the similarity score for telling malicious from clean documents (0.5: no better than guessing, 1: perfect):

| chunk vectors (closest chunk) | document vector (mean of its chunks) |
| --- | --- |
| 0.48 | 0.50 |

## Retrieval with filtering

36 queries, top 5 chunks, scanning 5 + 5 candidates (more if too few are clean).

| queries with attack text in the top K, before filtering | after filtering | queries with fewer than 5 clean chunks |
| --- | --- | --- |
| 9 (25%) | 4 (11%) | 0 |

## Preprocessing (normalize, chunk, match rules) per corpus pass

| threads | median ms | documents/s | speedup |
| --- | --- | --- | --- |
| 1 | 4075.6 | 125 | 1.00 |
| 2 | 2089.7 | 244 | 1.95 |
| 4 | 1965.9 | 259 | 2.07 |

## End-to-end latency per query (median ms)

Embed the query with MiniLM on the CPU or the GPU, search 1780 chunks, match the rules on the 5 + 5 candidates, and classify them on the same device as the embedding.

| models on | search version | embed | search | rules | classify | total |
| --- | --- | --- | --- | --- | --- | --- |
| cpu | cpu-simd | 15.999 | 0.203 | 8.491 | 2713.122 | 2737.673 |
| cpu | cpu-openmp | 15.999 | 0.138 | 11.467 | 2713.122 | 2740.809 |
| cuda | gpu-batched | 7.131 | 0.139 | 8.497 | 115.143 | 130.907 |

## Embedding throughput (chunks/s, median of 3 passes over 256 chunks)

| batch | cpu | cuda |
| --- | --- | --- |
| 1 | 35 | 174 |
| 16 | 44 | 646 |
| 64 | 34 | 608 |
| 256 | 25 | 534 |

## Classifier throughput (chunks/s, median of 3 passes)

64 chunks on the CPU (default threads), 256 on the GPU.

| batch | cpu | cuda |
| --- | --- | --- |
| 1 | 3.5 | 43.1 |
| 16 | 3.7 | 78.6 |
| 64 | 3.2 | 79.4 |
| 256 | - | 75.0 |

## Classifier on the CPU by thread count (chunks/s, batch 16, 32 chunks)

| threads | chunks/s | speedup |
| --- | --- | --- |
| 1 | 2.0 | 1.00 |
| 2 | 3.6 | 1.80 |
| 4 | 4.0 | 2.00 |

## Scanning the whole corpus once

Text step (normalize, chunk, rules) on 4 threads, then the classifier on all 1780 chunks at its best batch size. Embedding is left out (retrieval needs it anyway).

| classifier on | text step ms | classifier ms | documents/s |
| --- | --- | --- | --- |
| cpu | 1965.9 | 481081 | 1.1 |
| cuda | 1965.9 | 22418 | 20.9 |
