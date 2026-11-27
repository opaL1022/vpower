| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |
|--|--|--:|--:|--:|--:|--:|
| (a) | mixed4096 | 15.47 | 3960 | 基準 | 15.05 | 基準 |
| (a) | pd_prio_go | 12.87 | 3295 | -16.8% | 10.73 | -28.7% |
| (a) | pd_prio_go+EAGLE3 | 13.83 | 3540 | -10.6% | 8.58 | -43.0% |
| (b) | mixed4096 | 24.43 | 12508 | 基準 | 24.03 | 基準 |
| (b) | mixed4096+EAGLE3 | 29.98 | 15350 | +22.7% | 28.12 | +17.0% |
| (b) | pd_prio_go | 20.87 | 10685 | -14.6% | 16.86 | -29.8% |
| (b) | pd_prio_go+EAGLE3 | 19.95 | 10214 | -18.3% | 15.67 | -34.8% |
| (c) | mixed4096 | 3.34 | 855 | 基準 | 1.91 | 基準 |
| (c) | mixed4096+EAGLE3 | 4.07 | 1042 | +21.9% | 2.57 | +34.6% |
| (c) | pd_prio_go | 3.57 | 914 | +6.9% | 2.75 | +44.0% |
| (c) | pd_prio_go+EAGLE3 | 4.04 | 1034 | +21.0% | 2.75 | +44.0% |
| (d) | mixed4096 | 8.31 | 2127 | 基準 | 1.00 | 基準 |
| (d) | mixed4096+EAGLE3 | 7.94 | 2033 | -4.5% | 1.00 | +0.0% |
| (d) | pd_prio_go+EAGLE3 | 7.72 | 1976 | -7.1% | 3.60 | +260.0% |

各家族勝者（FINAL）：

| SLO | (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 tight @90% | mixed4096 by +11.9% over pd_prio_go+EAGLE3 | mixed4096+EAGLE3 by +22.7% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | mixed4096 by +4.7% over mixed4096+EAGLE3 |
| v1 tight @99% | mixed4096 by +40.3% over pd_prio_go | mixed4096+EAGLE3 by +17.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | pd_prio_go+EAGLE3 by +260.0% over mixed4096 |
| Sarathi P99 TBT<=3T_iter | pd_prio_go by +114.3% over mixed4096 | pd_prio_go by >+75.0% over mixed4096 | mixed4096 by >+50.0% over mixed4096+EAGLE3 | mixed4096 by >+150.0% over mixed4096+EAGLE3 |
| Sarathi P99 TBT<=5T_iter | pd_prio_go by +46.2% over pd_prio_go+EAGLE3 | pd_prio_go by +39.1% over mixed4096 | pd_prio_go by +84.0% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 |
| Sarathi P99 TBT<=10T_iter | 判不出 | 判不出 | pd_prio_go by +24.0% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +150.0% over mixed4096 |
| deadline TBT_slo=2T_iter @90% | pd_prio_go+EAGLE3 by +173.1% over pd_prio_go | mixed4096+EAGLE3 by +11.4% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +6.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +9.7% over mixed4096+EAGLE3 |
| deadline TBT_slo=3T_iter @90% | pd_prio_go+EAGLE3 by +24.3% over pd_prio_go | pd_prio_go+EAGLE3 by +4.9% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +14.4% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +29.0% over mixed4096+EAGLE3 |
| deadline TBT_slo=5T_iter @90% | pd_prio_go+EAGLE3 by +15.0% over pd_prio_go | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +18.0% over pd_prio_go | pd_prio_go+EAGLE3 by +22.9% over mixed4096+EAGLE3 |
| joint @90% | pd_prio_go by +56.6% over pd_prio_go+EAGLE3 | pd_prio_go by +51.6% over mixed4096 | pd_prio_go by +94.5% over mixed4096 | tie (<2%): mixed4096 +0.5% over mixed4096+EAGLE3 |
| joint @99% | pd_prio_go by +59.6% over pd_prio_go+EAGLE3 | pd_prio_go by +55.1% over mixed4096 | pd_prio_go by +98.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +1.0% over mixed4096 |

PD 臂切 chunk 的比例（adapt.csv：每個形成的 prefill batch 記一筆）：

- (a) pd_prio_go (job 869840): chunk-mode decisions 0/4332 (0.0%); server log: 0 of 4200 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (a) pd_prio_go+EAGLE3 (job 869840): chunk-mode decisions 0/2968 (0.0%); server log: 0 of 2800 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go (job 866941): chunk-mode decisions 4016/4016 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go+EAGLE3 (job 866941): chunk-mode decisions 4145/4145 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go (job 866942): chunk-mode decisions 2/1696 (0.1%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go+EAGLE3 (job 866942): chunk-mode decisions 3/1625 (0.2%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go+EAGLE3 (job 869841): chunk-mode decisions 3920/4109 (95.4%); server log: 865 of 4000 prefill launches contained a chunk, 486 pipelined middle chunks, reuse while the step was running = 0
