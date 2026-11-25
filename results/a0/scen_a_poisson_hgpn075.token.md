TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.60 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.52 | 15.05 |
| mixed4096+EAGLE3 | 18.35 | 17.77 |
| pd_prio_go | 13.02 | <11 |
| pd_prio_go+EAGLE3_sync | 17.79 | <16 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | 12.50 | 11.20 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <14 | <14 |
| mixed4096+EAGLE3 | <17 | <17 |
| pd_prio_go | 11.50 | <11 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | <14 |
| mixed4096+EAGLE3 | 17.50 | <17 |
| pd_prio_go | >=15 | >=15 |
| pd_prio_go+EAGLE3_sync | >=20 | <16 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.76 / 0.00 / 0.00; r18: 0.39 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r17: 1.00 / 0.14 / 0.00; r18: 0.99 / 0.04 / 0.00; r19: 0.74 / 0.02 / 0.00; r20: 0.60 / 0.01 / 0.00; r21: 0.22 / 0.00 / 0.00 |
| pd_prio_go | r11: 0.98 / 0.10 / 0.00; r12: 0.96 / 0.03 / 0.00; r13: 0.90 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.75 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3_sync | r16: 0.97 / 0.31 / 0.00; r17: 0.94 / 0.13 / 0.00; r18: 0.89 / 0.08 / 0.00; r19: 0.91 / 0.08 / 0.00; r20: 0.80 / 0.02 / 0.00 |
