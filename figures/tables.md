# Experiment tables

Times are medians over the measured repetitions; IQR is the interquartile range.


### Headline: N = 1,000,000, D = 384, K = 10 (Kaggle)

| B | version | ms per query | IQR | speedup vs cpu-scalar | speedup vs cpu-openmp | GPU setup ms | break-even queries |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cpu-scalar | 490 | 484-508 | 1 | 0.121 | - | - |
| 1 | cpu-simd | 132 | 131-132 | 3.71 | 0.45 | - | - |
| 1 | cpu-openmp | 59.4 | 58.5-60.3 | 8.25 | 1 | - | - |
| 1 | gpu-coalesced | 8.27 | 8.25-8.32 | 59.2 | 7.18 | 2064 | 40.4 |
| 1 | gpu-topk | 8.28 | 8.24-8.35 | 59.1 | 7.17 | 2000 | 39.1 |
| 1 | gpu-batched | 8.26 | 8.19-8.39 | 59.3 | 7.19 | 2043 | 40 |
| 64 | cpu-scalar | 477 | 472-480 | 1 | 0.0428 | - | - |
| 64 | cpu-simd | 58.3 | 57.9-58.9 | 8.18 | 0.351 | - | - |
| 64 | cpu-openmp | 20.4 | 20.1-20.8 | 23.3 | 1 | - | - |
| 64 | gpu-coalesced | 8.26 | 8.23-8.27 | 57.7 | 2.47 | 2034 | 167 |
| 64 | gpu-topk | 7.55 | 7.53-7.56 | 63.2 | 2.71 | 1994 | 155 |
| 64 | gpu-batched | 1.59 | 1.59-1.59 | 300 | 12.9 | 2030 | 108 |

CPU times for B = 64 are measured on one block of 8 queries. GPU setup is CUDA initialization plus corpus upload, paid once; break-even is how many queries it takes for the GPU's lower time per query to repay it against cpu-openmp.


### Batch size (E3): share of GPU search time, N = 1,000,000

| B | version | ms per query | score kernel % | top-K kernel % | copy back + host select % | SM clock MHz |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | gpu-coalesced | 8.27 | 84 | 0.033 | 16 | 697.5 |
| 1 | gpu-topk | 8.28 | 84 | 15 | 0.46 | 757.5 |
| 1 | gpu-batched | 8.26 | 83 | 17 | 0.43 | 855 |
| 8 | gpu-coalesced | 8.26 | 84 | 0.0033 | 16 | 1208 |
| 8 | gpu-topk | 7.65 | 91 | 8.9 | 0.21 | 1144 |
| 8 | gpu-batched | 1.78 | 51 | 48 | 0.86 | 832.5 |
| 64 | gpu-coalesced | 8.26 | 84 | 0.00038 | 16 | 1268 |
| 64 | gpu-topk | 7.55 | 92 | 7.7 | 0.18 | 1268 |
| 64 | gpu-batched | 1.59 | 57 | 42 | 0.82 | 1042 |
| 256 | gpu-coalesced | 8.25 | 84 | 0.00012 | 16 | 1072 |
| 256 | gpu-topk | 7.5 | 93 | 7.2 | 0.17 | 1058 |
| 256 | gpu-batched | 1.6 | 58 | 40 | 0.79 | 795 |


### Kernel variants (E4): N = 1,000,000, B = 64

| version | search ms | score kernel ms | GB/s read | GFLOP/s | % of roofline | SM clock MHz |
| --- | --- | --- | --- | --- | --- | --- |
| gpu-basic | 1447 | 1364 | 72.1 | 36 | 23 | 1028 |
| gpu-coalesced | 528 | 445 | 221 | 111 | 69 | 1268 |
| gpu-topk | 483 | 445 | 221 | 111 | 69 | 1268 |
| gpu-batched | 102 | 58.4 | 210 | 841 | 66 | 1042 |

Roofline: min(8100 GFLOP/s, intensity x 320 GB/s), T4 datasheet. GB/s counts each pass over the corpus (one per query, one per 8 queries for gpu-batched).


### Block size (E5): gpu-coalesced, N = 1,000,000, B = 64

| threads per block | score kernel ms | search ms |
| --- | --- | --- |
| 64 | 452 | 536 |
| 128 | 448 | 534 |
| 256 | 445 | 528 |
| 512 | 436 | 520 |


GPU SM clock while busy, across GPU configurations: min 638, median 1009, max 1440 MHz; highest temperature 73 C.


### CPU scaling (E6, E7): cpu-openmp, B = 8

| platform | threads | ms (N = 1,000,000) | speedup | efficiency | weak efficiency (250,000 per thread) |
| --- | --- | --- | --- | --- | --- |
| Kaggle | 1 | 465 | 1 | 1 | 1 |
| Kaggle | 2 | 238 | 1.95 | 0.976 | 0.955 |
| Kaggle | 4 | 163 | 2.84 | 0.711 | 0.71 |
| Apple M4 | 1 | 147 | 1 | 1 | 1 |
| Apple M4 | 2 | 75 | 1.96 | 0.981 | 0.976 |
| Apple M4 | 4 | 38.2 | 3.85 | 0.963 | 0.964 |
| Apple M4 | 8 | 31.2 | 4.72 | 0.591 | 0.651 |
| Apple M4 | 10 | 27.7 | 5.32 | 0.532 | 0.574 |


### MPI (E8)

| platform | backend | ranks | threads | N | B | local ms | gather ms | merge ms | search ms | gather + merge % | speedup vs 1 rank | weak efficiency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | cpu-openmp | 1 | 1 | 250000 | 8 | 115 | 0.0221 | 0.0983 | 115 | 0.1 | 1 | - |
| Kaggle | cpu-openmp | 2 | 1 | 500000 | 8 | 118 | 0.0282 | 0.103 | 118 | 0.11 | - | 0.978 |
| Kaggle | cpu-openmp | 1 | 1 | 1000000 | 8 | 461 | 0.0233 | 0.0983 | 461 | 0.026 | 1 | - |
| Kaggle | cpu-openmp | 1 | 4 | 1000000 | 8 | 166 | 0.0261 | 0.109 | 167 | 0.081 | 2.77 | - |
| Kaggle | cpu-openmp | 2 | 1 | 1000000 | 8 | 236 | 0.0307 | 0.112 | 237 | 0.06 | 1.95 | - |
| Kaggle | cpu-openmp | 2 | 2 | 1000000 | 8 | 167 | 0.0349 | 0.124 | 167 | 0.095 | 2.76 | - |
| Kaggle | cpu-openmp | 4 | 1 | 1000000 | 8 | 174 | 0.0461 | 0.19 | 174 | 0.14 | 2.64 | 0.662 |
| Kaggle | gpu-batched | 1 | 1 | 1000000 | 8 | 15.3 | 0.0095 | 0.06 | 15.4 | 0.45 | 1 | - |
| Kaggle | gpu-batched | 2 | 1 | 1000000 | 8 | 9.26 | 0.0176 | 0.0772 | 9.35 | 1 | 1.64 | - |
| Kaggle | gpu-batched | 1 | 1 | 1000000 | 64 | 104 | 0.0116 | 0.0925 | 104 | 0.1 | 1 | - |
| Kaggle | gpu-batched | 2 | 1 | 1000000 | 64 | 49.8 | 0.0174 | 0.125 | 50 | 0.28 | 2.08 | - |
| Kaggle | gpu-batched | 2 | 1 | 2000000 | 64 | 104 | 0.0207 | 0.135 | 104 | 0.15 | - | 0.999 |
| Apple M4 | cpu-openmp | 1 | 1 | 250000 | 8 | 36.9 | 0.004 | 0.0215 | 36.9 | 0.069 | 1 | - |
| Apple M4 | cpu-openmp | 2 | 1 | 500000 | 8 | 37.5 | 0.006 | 0.0225 | 37.5 | 0.076 | - | 0.983 |
| Apple M4 | cpu-openmp | 1 | 1 | 1000000 | 8 | 147 | 0.0055 | 0.027 | 147 | 0.022 | 1 | - |
| Apple M4 | cpu-openmp | 1 | 4 | 1000000 | 8 | 38.2 | 0.006 | 0.026 | 38.3 | 0.084 | 3.85 | - |
| Apple M4 | cpu-openmp | 2 | 1 | 1000000 | 8 | 75 | 0.008 | 0.0265 | 75 | 0.046 | 1.97 | - |
| Apple M4 | cpu-openmp | 2 | 2 | 1000000 | 8 | 38.2 | 0.007 | 0.0285 | 38.2 | 0.093 | 3.86 | - |
| Apple M4 | cpu-openmp | 4 | 1 | 1000000 | 8 | 38.2 | 0.008 | 0.025 | 38.3 | 0.086 | 3.85 | 0.964 |

Speedup compares with 1 rank x 1 thread at the same N; weak efficiency compares with 1 rank holding N / ranks documents.


### Configurations of at least 1 ms with coefficient of variation above 5%

| platform | program | configuration | median ms | CV % |
| --- | --- | --- | --- | --- |
| Kaggle | cpu | backend=cpu-openmp, n=10000, b=8, threads=4 | 1.62 | 5.8 |
| Kaggle | cpu | backend=cpu-openmp, n=100000, b=1, threads=4 | 5.6 | 7.0 |
| Kaggle | cpu | backend=cpu-openmp, n=100000, b=8, threads=4 | 16.8 | 5.7 |
| Kaggle | cpu | backend=cpu-openmp, n=500000, b=8, threads=2 | 122 | 5.8 |
| Kaggle | cpu | backend=cpu-simd, n=10000, b=8, threads=1 | 4.09 | 6.9 |
| Kaggle | gpu | backend=gpu-batched, n=10000, b=64, block=256 | 1.39 | 9.1 |
| Kaggle | gpu | backend=gpu-batched, n=100000, b=64, block=256 | 10.8 | 17.6 |
| Kaggle | gpu | backend=gpu-batched, n=1000000, b=8, block=256 | 14.2 | 13.4 |
| Kaggle | gpu | backend=gpu-batched, n=2000000, b=64, block=256 | 210 | 5.6 |
| Kaggle | gpu | backend=gpu-coalesced, n=10000, b=64, block=256 | 5.88 | 6.7 |
| Kaggle | mpi | backend=cpu-openmp, ranks=2, threads=2, n=1000000, b=8 | 167 | 5.4 |
| Apple M4 | mpi | backend=cpu-openmp, ranks=1, threads=1, n=1000000, b=8 | 147 | 6.0 |

Runs under 1 ms are left out: at that scale scheduling jitter alone exceeds 5%.


Second session: 73 configurations repeated; median change 4.2%, 27 changed by more than 5%.


### Repeated configurations that changed by more than 5%

| program | configuration | change % |
| --- | --- | --- |
| cpu | backend=cpu-openmp, n=1000, b=8, threads=4 | +12.3 |
| cpu | backend=cpu-openmp, n=10000, b=8, threads=4 | +7.8 |
| cpu | backend=cpu-openmp, n=100000, b=8, threads=4 | +6.0 |
| cpu | backend=cpu-openmp, n=1000000, b=8, threads=4 | +11.2 |
| cpu | backend=cpu-openmp, n=2000000, b=8, threads=4 | +9.6 |
| cpu | backend=cpu-scalar, n=1000, b=1, threads=1 | +6.1 |
| cpu | backend=cpu-scalar, n=1000, b=8, threads=1 | +6.9 |
| cpu | backend=cpu-scalar, n=10000, b=1, threads=1 | +8.8 |
| cpu | backend=cpu-scalar, n=100000, b=1, threads=1 | +5.3 |
| cpu | backend=cpu-scalar, n=2000000, b=1, threads=1 | +5.4 |
| cpu | backend=cpu-simd, n=1000, b=1, threads=1 | +11.9 |
| cpu | backend=cpu-simd, n=1000, b=8, threads=1 | +8.5 |
| cpu | backend=cpu-simd, n=10000, b=1, threads=1 | +9.5 |
| cpu | backend=cpu-simd, n=10000, b=8, threads=1 | +7.3 |
| cpu | backend=cpu-simd, n=1000000, b=8, threads=1 | +5.2 |
| gpu | backend=gpu-batched, n=1000, b=1, block=256 | +7.2 |
| gpu | backend=gpu-batched, n=1000, b=64, block=256 | +29.1 |
| gpu | backend=gpu-batched, n=10000, b=1, block=256 | -14.3 |
| gpu | backend=gpu-batched, n=10000, b=64, block=256 | -9.2 |
| gpu | backend=gpu-coalesced, n=1000, b=64, block=256 | +8.9 |
| gpu | backend=gpu-coalesced, n=10000, b=1, block=256 | +9.0 |
| gpu | backend=gpu-topk, n=1000, b=64, block=256 | +16.4 |
| mpi | backend=cpu-openmp, ranks=1, threads=1, n=1000000, b=8 | +8.2 |
| mpi | backend=cpu-openmp, ranks=1, threads=4, n=1000000, b=8 | +8.1 |
| mpi | backend=cpu-openmp, ranks=2, threads=2, n=1000000, b=8 | +7.1 |
| mpi | backend=cpu-openmp, ranks=4, threads=1, n=1000000, b=8 | +6.5 |
| mpi | backend=gpu-batched, ranks=1, threads=1, n=1000000, b=8 | -9.1 |

