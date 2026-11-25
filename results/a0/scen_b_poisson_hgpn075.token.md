TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.43 ms; TTFT_solo at L = 511: 18 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 24.44 | 24.03 |
| mixed4096+EAGLE3 | 28.96 | 28.06 |
| pd_prio_go | 20.58 | <18 |
| pd_prio_go+EAGLE3_sync | 19.64 | <16 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 22.26 | 22.03 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | 20.31 | 19.33 |
| pd_prio_go+EAGLE3_sync | 19.95 | 16.91 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+EAGLE3_sync | <16 | <16 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <22 | <22 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | 19.00 | <18 |
| pd_prio_go+EAGLE3_sync | 17.00 | <16 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=30 | 25.00 |
| mixed4096+EAGLE3 | >=34 | 27.00 |
| pd_prio_go | >=26 | >=26 |
| pd_prio_go+EAGLE3_sync | >=24 | >=24 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.56 / 0.00 / 0.00; r28: 0.39 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r26: 1.00 / 0.12 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.80 / 0.07 / 0.00; r32: 0.71 / 0.06 / 0.00; r34: 0.33 / 0.03 / 0.00 |
| pd_prio_go | r18: 0.98 / 0.01 / 0.00; r20: 0.93 / 0.00 / 0.00; r22: 0.82 / 0.00 / 0.00; r24: 0.74 / 0.00 / 0.00; r26: 0.52 / 0.00 / 0.00 |
| pd_prio_go+EAGLE3_sync | r16: 0.99 / 0.43 / 0.00; r18: 0.95 / 0.25 / 0.00; r20: 0.89 / 0.16 / 0.00; r22: 0.80 / 0.10 / 0.00; r24: 0.67 / 0.06 / 0.00 |
