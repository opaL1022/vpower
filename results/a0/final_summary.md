| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |
|--|--|--:|--:|--:|--:|--:|
| (a) | mixed4096 | 15.49 | 3965 | 基準 | 15.05 | 基準 |
| (a) | mixed4096+EAGLE3 | 18.47 | 4728 | +19.2% | 18.02 | +19.7% |
| (a) | pd_prio_go | 12.88 | 3297 | -16.8% | 10.73 | -28.7% |
| (a) | pd_prio_go+EAGLE3 | 14.17 | 3628 | -8.5% | 8.67 | -42.4% |
| (b) | mixed4096 | 24.43 | 12508 | 基準 | 24.03 | 基準 |
| (b) | mixed4096+EAGLE3 | 29.98 | 15350 | +22.7% | 28.12 | +17.0% |
| (b) | pd_prio_go | 20.87 | 10685 | -14.6% | 16.86 | -29.8% |
| (b) | pd_prio_go+EAGLE3 | 19.95 | 10214 | -18.3% | 15.67 | -34.8% |
| (c) | mixed4096 | 3.34 | 855 | 基準 | 1.91 | 基準 |
| (c) | mixed4096+EAGLE3 | 4.07 | 1042 | +21.9% | 2.57 | +34.6% |
| (c) | pd_prio_go | 3.57 | 914 | +6.9% | 2.75 | +44.0% |
| (c) | pd_prio_go+EAGLE3 | 4.04 | 1034 | +21.0% | 2.75 | +44.0% |
| (d) | mixed4096 | 8.31 | 2127 | 基準 | 1.00 | 基準 |
| (d) | mixed4096+EAGLE3 | 8.24 | 2109 | -0.8% | 1.00 | +0.0% |
| (d) | pd_prio_go | 7.85 | 2010 | -5.5% | 4.17 | +317.0% |
| (d) | pd_prio_go+EAGLE3 | 7.69 | 1969 | -7.5% | 4.00 | +300.0% |

各家族勝者（FINAL）：

| SLO | (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 tight @90% | mixed4096+EAGLE3 by +19.2% over mixed4096 | mixed4096+EAGLE3 by +22.7% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | tie (<2%): mixed4096 +0.8% over mixed4096+EAGLE3 |
| v1 tight @99% | mixed4096+EAGLE3 by +19.7% over mixed4096 | mixed4096+EAGLE3 by +17.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | pd_prio_go by +4.2% over pd_prio_go+EAGLE3 |
| Sarathi P99 TBT<=3T_iter | pd_prio_go by +114.3% over mixed4096 | pd_prio_go by >+75.0% over mixed4096 | mixed4096 by >+50.0% over mixed4096+EAGLE3 | tie (<2%): pd_prio_go +0.0% over mixed4096 |
| Sarathi P99 TBT<=5T_iter | pd_prio_go by +46.2% over pd_prio_go+EAGLE3 | pd_prio_go by +39.1% over mixed4096 | pd_prio_go by +84.0% over mixed4096 | pd_prio_go by +40.0% over mixed4096 |
| Sarathi P99 TBT<=10T_iter | 判不出 | 判不出 | pd_prio_go by +24.0% over pd_prio_go+EAGLE3 | pd_prio_go by +20.7% over pd_prio_go+EAGLE3 |
| deadline TBT_slo=2T_iter @90% | pd_prio_go+EAGLE3 by +2.8% over mixed4096+EAGLE3 | mixed4096+EAGLE3 by +11.4% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +6.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +10.3% over mixed4096+EAGLE3 |
| deadline TBT_slo=3T_iter @90% | pd_prio_go+EAGLE3 by +16.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +4.9% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +14.4% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +26.2% over mixed4096+EAGLE3 |
| deadline TBT_slo=5T_iter @90% | pd_prio_go+EAGLE3 by +17.8% over pd_prio_go | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +18.0% over pd_prio_go | pd_prio_go+EAGLE3 by +23.4% over mixed4096+EAGLE3 |
| joint @90% | pd_prio_go by +56.6% over pd_prio_go+EAGLE3 | pd_prio_go by +51.6% over mixed4096 | pd_prio_go by +94.5% over mixed4096 | pd_prio_go by +48.3% over mixed4096 |
| joint @99% | pd_prio_go by +59.6% over pd_prio_go+EAGLE3 | pd_prio_go by +55.1% over mixed4096 | pd_prio_go by +98.0% over mixed4096 | pd_prio_go by +198.0% over pd_prio_go+EAGLE3 |

PD 臂切 chunk 的比例（adapt.csv：每個形成的 prefill batch 記一筆）：

- (a) pd_prio_go (job 883011): chunk-mode decisions 0/4331 (0.0%); server log: 0 of 4200 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (a) pd_prio_go+EAGLE3 (job 883011): chunk-mode decisions 0/3065 (0.0%); server log: 0 of 3000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go (job 866941): chunk-mode decisions 4016/4016 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go+EAGLE3 (job 866941): chunk-mode decisions 4145/4145 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go (job 866942): chunk-mode decisions 2/1696 (0.1%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go+EAGLE3 (job 866942): chunk-mode decisions 3/1625 (0.2%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go (job 883051): chunk-mode decisions 3872/4074 (95.0%); server log: 886 of 4000 prefill launches contained a chunk, 471 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go+EAGLE3 (job 883051): chunk-mode decisions 3927/4114 (95.5%); server log: 868 of 4000 prefill launches contained a chunk, 485 pipelined middle chunks, reuse while the step was running = 0
