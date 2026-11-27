TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 147 ms, 8189: 148 ms, 8190: 148 ms, 8191: 150 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 8.31 | 1.00 |
| mixed4096+EAGLE3 | 7.94 | 1.00 |
| pd_prio_go+EAGLE3 | 7.72 | 3.60 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.53 | 1.30 |
| mixed4096+EAGLE3 | 3.83 | 1.20 |
| pd_prio_go+EAGLE3 | 4.21 | 1.50 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 4.45 | 2.50 |
| mixed4096+EAGLE3 | 5.29 | 3.00 |
| pd_prio_go+EAGLE3 | 6.71 | 3.75 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 5.93 | 4.36 |
| mixed4096+EAGLE3 | 7.73 | 4.31 |
| pd_prio_go+EAGLE3 | >=9.5 | 6.77 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.09 | 1.00 |
| mixed4096+EAGLE3 | 4.07 | 1.00 |
| pd_prio_go+EAGLE3 | 4.08 | 3.60 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.50 | <1 |
| mixed4096+EAGLE3 | 3.50 | <1 |
| pd_prio_go+EAGLE3 | 2.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| mixed4096+EAGLE3 | 7.25 | 2.50 |
| pd_prio_go+EAGLE3 | 7.25 | 2.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 7.25 | 2.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go+EAGLE3 | >=9.5 | 4.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=9.5 | 3.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go+EAGLE3 | >=9.5 | >=9.5 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.83 / 0.00; r6.5: 0.95 / 0.39 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 0.99 / 0.98; r3: 0.99 / 0.99 / 0.99; r4: 0.96 / 0.96 / 0.96; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.87 / 0.00; r8: 0.90 / 0.71 / 0.00; r9.5: 0.86 / 0.57 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 1.00; r3: 1.00 / 1.00 / 1.00; r4: 0.98 / 0.99 / 0.98; r5: 0.98 / 0.96 / 0.00; r6.5: 0.96 / 0.92 / 0.00; r8: 0.89 / 0.78 / 0.00; r9.5: 0.82 / 0.65 / 0.00 |
