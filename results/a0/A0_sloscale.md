### a0t+a0tm

#### workload (a) -- thresholds from mixed4096 solo: TTFT_solo 42.1 ms, TPOT_solo 3.61 ms, T_iter 3.61 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (79 ms / 6.8 ms) | s=0.4 (126 ms / 10.8 ms) | s=0.5 (158 ms / 13.5 ms) | s=0.75 (237 ms / 20.3 ms) | s=1 (315 ms / 27.1 ms) | TBT m=2 (7.2 ms) | TBT m=3 (10.8 ms) | TBT m=5 (18.0 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk4096 | <6 / <6 | 6.33 / 6.34 | 8.00 / 7.78 | 11.28 / 11.27 | 13.41 / 13.42 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192 | <6 / <6 | 6.36 / 6.36 | 7.92 / 8.00 | 11.31 / 11.37 | 13.42 / 13.46 | <6 / <6 | <6 / <6 | <6 / <6 |
| pdprio | <6 / <6 | <6 / <6 | <6 / <6 | 11.12 / 11.56 | 13.80 / 13.95 | <6 / <6 | <6 / <6 | 6 / 6 |
| mixed2048 | <6 / <6 | 6.52 / 6.53 | 9.13 / 9.15 | 13.08 / 13.09 | 13.68 / 13.69 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixfix2048 | <6 / <6 | 6.50 / 6.48 | 9.16 / 9.13 | 13.14 / 13.12 | 14.05 / 13.85 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixfix2048@a0tm | <6 / <6 | 6.52 / 6.53 | 9.17 / 9.18 | 13.13 / 13.12 | 13.72 / 13.81 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixed4096 | <6 / <6 | 6.78 / 6.76 | 9.61 / 9.57 | 13.46 / 13.44 | 17.20 / 17.20 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixfix4096 | <6 / <6 | 6.76 / 6.73 | 9.60 / 9.55 | 13.46 / 13.44 | 17.20 / 17.20 | <6 / <6 | <6 / <6 | <6 / <6 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: pdprio 6.00, mixfix4096 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00
- s=0.4: mixed4096 6.77, mixfix4096 6.75, mixfix2048@a0tm 6.53, mixed2048 6.53
- s=0.5: mixed4096 9.59, mixfix4096 9.57, mixfix2048@a0tm 9.18, mixfix2048 9.14
- s=0.75: mixfix4096 13.45, mixed4096 13.45, mixfix2048 13.13, mixfix2048@a0tm 13.12
- s=1: mixfix4096 17.20, mixed4096 17.20, mixfix2048 13.95, pdprio 13.88
- TBT m2: pdprio 6.00, mixfix4096 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00
- TBT m3: pdprio 6.00, mixfix4096 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00
- TBT m5: pdprio 6.00, mixfix4096 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00

#### workload (b) -- thresholds from mixed4096 solo: TTFT_solo 19.7 ms, TPOT_solo 3.54 ms, T_iter 3.54 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (37 ms / 6.6 ms) | s=0.4 (59 ms / 10.6 ms) | s=0.5 (74 ms / 13.3 ms) | s=0.75 (111 ms / 19.9 ms) | s=1 (148 ms / 26.5 ms) | TBT m=2 (7.1 ms) | TBT m=3 (10.6 ms) | TBT m=5 (17.7 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk4096 | <6 / <6 | 10.24 / 10.25 | 13.56 / 13.61 | 15.64 / 15.66 | 15.69 / 15.71 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192 | <6 / <6 | 10.33 / 10.25 | 13.83 / 13.60 | 15.74 / 15.66 | 15.78 / 15.71 | <6 / <6 | <6 / <6 | <6 / <6 |
| pdprio | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | 6 / 10 |
| mixed2048 | <6 / <6 | 11.69 / 13.08 | 17.28 / 17.40 | 17.38 / 17.44 | 17.39 / 17.47 | <6 / <6 | <6 / <6 | 10 / 10 |
| mixfix2048 | <6 / <6 | 13.05 / 12.08 | 17.39 / 17.37 | 17.44 / 17.40 | 17.47 / 17.42 | <6 / <6 | <6 / <6 | 10 / 10 |
| mixfix2048@a0tm | <6 / <6 | 13.07 / 13.07 | 17.40 / 17.43 | 17.44 / 17.45 | 17.47 / 17.49 | <6 / <6 | <6 / <6 | 10 / 10 |
| mixed4096 | <6 | 11.97 | 17.38 | 17.40 | 17.43 | <6 | <6 | 10 |
| mixed8192 | <6 | 11.88 | 17.38 | 17.40 | 17.42 | <6 | <6 | 10 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: pdprio 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00, mixed8192 6.00
- s=0.4: mixfix2048@a0tm 13.07, mixfix2048 12.57, mixed2048 12.38, mixed4096 11.97
- s=0.5: mixfix2048@a0tm 17.41, mixfix2048 17.38, mixed8192 17.38, mixed4096 17.38
- s=0.75: mixfix2048@a0tm 17.45, mixfix2048 17.42, mixed2048 17.41, mixed8192 17.40
- s=1: mixfix2048@a0tm 17.48, mixfix2048 17.45, mixed4096 17.43, mixed2048 17.43
- TBT m2: pdprio 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00, mixed8192 6.00
- TBT m3: pdprio 6.00, mixfix2048@a0tm 6.00, mixfix2048 6.00, mixed8192 6.00
- TBT m5: mixfix2048@a0tm 10.00, mixfix2048 10.00, mixed8192 10.00, mixed4096 10.00
### a0

#### workload (a) -- thresholds from mixed2048 solo: TTFT_solo 53.8 ms, TPOT_solo 3.76 ms, T_iter 3.76 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (101 ms / 7.1 ms) | s=0.4 (161 ms / 11.3 ms) | s=0.5 (202 ms / 14.1 ms) | s=0.75 (302 ms / 21.2 ms) | s=1 (403 ms / 28.2 ms) | TBT m=2 (7.5 ms) | TBT m=3 (11.3 ms) | TBT m=5 (18.8 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk512 | <6 / <6 | <6 / <6 | <6 / <6 | 6.51 / 6.51 | 8.37 / 8.37 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk1024 | <6 / <6 | <6 / <6 | 6.52 / 6.47 | 9.58 / 9.55 | 11.09 / 10.93 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk2048 | <6 / <6 | <6 / <6 | 6.60 / 6.66 | 9.66 / 9.68 | 11.45 / 11.53 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk4096 | <6 / <6 | 6.21 / 6.25 | 7.17 / 7.29 | 11.12 / 11.16 | 13.29 / 13.30 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192 | <6 / <6 | 6.30 / 6.27 | 7.48 / 7.37 | 11.20 / 11.15 | 13.31 / 13.30 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk512_noov | <6 / <6 | <6 / <6 | <6 / <6 | 6.02 / <6 | 6.39 / 6.37 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk1024_noov | <6 / <6 | <6 / <6 | <6 / <6 | 6.73 / 6.59 | 9.28 / 9.18 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk2048_noov | <6 / <6 | <6 / <6 | <6 / 6.21 | 9.14 / 9.30 | 9.73 / 10.54 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk4096_noov | <6 / <6 | <6 / <6 | 6.59 / 6.50 | 9.67 / 9.63 | 12.07 / 11.65 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192_noov | <6 / <6 | <6 / <6 | 6.66 / 6.48 | 9.82 / 9.61 | 12.39 / 11.60 | <6 / <6 | <6 / <6 | <6 / <6 |
| pdprio | <6 / <6 | <6 / <6 | 7.19 / 6.37 | 11.42 / 11.11 | 13.58 / 13.48 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixed2048 | <6 / <6 | 6.54 / 6.48 | 9.09 / 9.02 | 12.12 / 11.83 | 13.49 / 13.34 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixfix2048 | <6 / <6 | 6.54 / 6.52 | 9.13 / 9.09 | 12.82 / 12.77 | 13.52 / 13.52 | <6 / <6 | <6 / <6 | <6 / <6 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- s=0.4: mixfix2048 6.53, mixed2048 6.51, chunk8192 6.29, chunk4096 6.23
- s=0.5: mixfix2048 9.11, mixed2048 9.05, chunk8192 7.43, chunk4096 7.23
- s=0.75: mixfix2048 12.79, mixed2048 11.97, pdprio 11.27, chunk8192 11.18
- s=1: pdprio 13.53, mixfix2048 13.52, mixed2048 13.41, chunk8192 13.30
- TBT m2: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- TBT m3: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- TBT m5: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00

#### workload (b) -- thresholds from mixed2048 solo: TTFT_solo 20.6 ms, TPOT_solo 3.68 ms, T_iter 3.69 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (39 ms / 6.9 ms) | s=0.4 (62 ms / 11.0 ms) | s=0.5 (77 ms / 13.8 ms) | s=0.75 (116 ms / 20.7 ms) | s=1 (154 ms / 27.6 ms) | TBT m=2 (7.4 ms) | TBT m=3 (11.1 ms) | TBT m=5 (18.5 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk512 | <6 / <6 | 6.90 / 6.87 | 10.77 / 10.78 | 13.70 / 13.73 | 13.77 / 13.82 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk1024 | <6 / <6 | 10.27 / 10.32 | 13.63 / 13.69 | 15.28 / 15.32 | 15.33 / 15.34 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk2048 | <6 / <6 | 10.24 / 10.25 | 13.56 / 13.55 | 15.34 / 15.35 | 15.37 / 15.37 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk4096 | <6 / <6 | 10.36 / 10.25 | 14.02 / 13.49 | 15.44 / 15.33 | 15.46 / 15.37 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192 | <6 / <6 | 10.38 / 10.37 | 13.96 / 13.90 | 15.44 / 15.43 | 15.46 / 15.45 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk512_noov | <6 / <6 | 6.39 / 6.03 | 6.70 / 6.61 | 10.61 / 10.53 | 10.61 / 10.54 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk1024_noov | <6 / <6 | 6.48 / 6.59 | 10.16 / 10.27 | 13.15 / 13.32 | 13.19 / 13.32 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk2048_noov | <6 / <6 | 6.54 / <6 | 10.32 / 6.72 | 13.28 / 10.79 | 13.31 / 10.86 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk4096_noov | <6 / <6 | 6.62 / <6 | 10.37 / 6.72 | 13.34 / 10.86 | 13.35 / 10.92 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk8192_noov | <6 / <6 | 6.57 / 6.05 | 10.33 / 6.74 | 13.23 / 10.91 | 13.24 / 10.95 | <6 / <6 | <6 / <6 | <6 / <6 |
| pdprio | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | <6 / <6 | 10 / 6 |
| mixed2048 | <6 / <6 | 13.13 / 13.13 | 17.21 / 17.19 | 17.23 / 17.23 | 17.25 / 17.25 | <6 / <6 | <6 / <6 | 10 / 10 |
| mixfix2048 | <6 / <6 | 13.23 / 13.15 | 17.20 / 17.20 | 17.23 / 17.23 | 17.26 / 17.25 | <6 / <6 | <6 / <6 | 10 / 10 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- s=0.4: mixfix2048 13.19, mixed2048 13.13, chunk8192 10.38, chunk4096 10.30
- s=0.5: mixed2048 17.20, mixfix2048 17.20, chunk8192 13.93, chunk4096 13.75
- s=0.75: mixfix2048 17.23, mixed2048 17.23, chunk8192 15.43, chunk4096 15.38
- s=1: mixfix2048 17.26, mixed2048 17.25, chunk8192 15.46, chunk4096 15.41
- TBT m2: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- TBT m3: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk8192_noov 6.00
- TBT m5: mixfix2048 10.00, mixed2048 10.00, pdprio 8.00, chunk8192_noov 6.00
### a8

#### workload (a) -- thresholds from mixed2048 solo: TTFT_solo 47.9 ms, TPOT_solo 4.05 ms, T_iter 4.05 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (90 ms / 7.6 ms) | s=0.4 (144 ms / 12.2 ms) | s=0.5 (179 ms / 15.2 ms) | s=0.75 (269 ms / 22.8 ms) | s=1 (359 ms / 30.4 ms) | TBT m=2 (8.1 ms) | TBT m=3 (12.1 ms) | TBT m=5 (20.2 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk1024 | <6 / <6 | 6.33 / 6.30 | 6.87 / 6.73 | 9.22 / 9.14 | 9.34 / 9.31 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk2048 | <6 / <6 | 9.09 / 9.16 | 9.63 / 9.70 | 11.26 / 11.30 | 12.20 / 12.43 | <6 / <6 | <6 / <6 | <6 / <6 |
| chunk4096 | <6 / <6 | 9.15 / 9.15 | 9.60 / 9.60 | 11.25 / 11.25 | 12.20 / 12.11 | <6 / <6 | <6 / <6 | <6 / <6 |
| pdprio | <6 / <6 | 7.04 / 7.00 | 9.30 / 9.25 | 11.15 / 11.15 | 12.58 / 12.57 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixed2048 | <6 / <6 | 9.53 / 9.52 | 10.68 / 10.89 | 13.06 / 13.09 | 13.23 / 13.23 | <6 / <6 | <6 / <6 | <6 / <6 |
| mixfix2048 | <6 / <6 | 9.51 / 9.49 | 10.64 / 10.60 | 13.14 / 13.12 | 13.23 / 13.23 | <6 / <6 | <6 / <6 | <6 / <6 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk4096 6.00
- s=0.4: mixed2048 9.52, mixfix2048 9.50, chunk4096 9.15, chunk2048 9.12
- s=0.5: mixed2048 10.79, mixfix2048 10.62, chunk2048 9.66, chunk4096 9.60
- s=0.75: mixfix2048 13.13, mixed2048 13.07, chunk2048 11.28, chunk4096 11.25
- s=1: mixfix2048 13.23, mixed2048 13.23, pdprio 12.57, chunk2048 12.31
- TBT m2: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk4096 6.00
- TBT m3: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk4096 6.00
- TBT m5: pdprio 6.00, mixfix2048 6.00, mixed2048 6.00, chunk4096 6.00

#### workload (b) -- thresholds from mixed2048 solo: TTFT_solo 17.9 ms, TPOT_solo 4.00 ms, T_iter 4.00 ms
goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2; Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s

| arm | s=0.25 (34 ms / 7.5 ms) | s=0.4 (54 ms / 12.0 ms) | s=0.5 (67 ms / 15.0 ms) | s=0.75 (101 ms / 22.5 ms) | s=1 (134 ms / 30.0 ms) | TBT m=2 (8.0 ms) | TBT m=3 (12.0 ms) | TBT m=5 (20.0 ms) |
|--|--|--|--|--|--|--|--|--|
| chunk1024 | 12.06 / 11.51 | 14.55 / 14.09 | 17.01 / 16.82 | 17.03 / 17.01 | 17.06 / 17.03 | <8 / <8 | <8 / <8 | 8 / 8 |
| chunk2048 | 12.17 / 12.04 | 15.02 / 15.11 | 17.07 / 17.20 | 17.12 / 17.24 | 17.15 / 17.27 | <8 / <8 | <8 / <8 | 8 / 8 |
| chunk4096 | 12.14 / 12.06 | 15.01 / 15.10 | 17.08 / 17.20 | 17.12 / 17.24 | 17.15 / 17.27 | <8 / <8 | <8 / <8 | 12 / 8 |
| pdprio | <8 / <8 | <8 / <8 | <8 / <8 | 12.40 / 13.06 | 12.59 / 13.39 | <8 / <8 | <8 / <8 | 8 / 8 |
| mixed2048 | 9.36 / <8 | 15.79 / 15.62 | 17.25 / 17.25 | 17.29 / 17.31 | 17.29 / 17.32 | <8 / <8 | 8 / 8 | 12 / 12 |
| mixfix2048 | <8 / 9.03 | 15.42 / 15.43 | 17.13 / 17.13 | 17.22 / 17.20 | 17.23 / 17.22 | <8 / <8 | 8 / 8 | 12 / 12 |

winner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):
- s=0.25: chunk2048 12.11, chunk4096 12.10, chunk1024 11.79, mixed2048 8.68
- s=0.4: mixed2048 15.70, mixfix2048 15.43, chunk2048 15.06, chunk4096 15.05
- s=0.5: mixed2048 17.25, chunk4096 17.14, chunk2048 17.13, mixfix2048 17.13
- s=0.75: mixed2048 17.30, mixfix2048 17.21, chunk4096 17.18, chunk2048 17.18
- s=1: mixed2048 17.30, mixfix2048 17.23, chunk4096 17.21, chunk2048 17.21
- TBT m2: pdprio 8.00, mixfix2048 8.00, mixed2048 8.00, chunk4096 8.00
- TBT m3: pdprio 8.00, mixfix2048 8.00, mixed2048 8.00, chunk4096 8.00
- TBT m5: mixfix2048 12.00, mixed2048 12.00, chunk4096 10.00, pdprio 8.00
DONE
