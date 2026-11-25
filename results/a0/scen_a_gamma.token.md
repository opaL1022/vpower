TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.60 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.92 | <1 |
| mixed4096+EAGLE3 | 1.51 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.43 | <1 |
| mixed4096+EAGLE3 | 1.37 | <1 |
| pd_prio_go | 1.02 | <1 |
| pd_prio_go+EAGLE3_sync | 1.26 | <1 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.50 | <1 |
| mixed4096+EAGLE3 | >=4 | <1 |
| pd_prio_go | 1.50 | <1 |
| pd_prio_go+EAGLE3_sync | 2.50 | <1 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | <1 |
| mixed4096+EAGLE3 | >=4 | <1 |
| pd_prio_go | >=4 | <1 |
| pd_prio_go+EAGLE3_sync | >=4 | <1 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | <1 |
| mixed4096+EAGLE3 | >=4 | 1.50 |
| pd_prio_go | >=4 | >=4 |
| pd_prio_go+EAGLE3_sync | >=4 | >=4 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.96 / 0.82 / 0.00; r2: 0.90 / 0.63 / 0.00; r3: 0.84 / 0.47 / 0.00; r4: 0.82 / 0.52 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.94 / 0.83 / 0.00; r2: 0.86 / 0.70 / 0.00; r3: 0.81 / 0.57 / 0.00; r4: 0.80 / 0.60 / 0.00 |
| pd_prio_go | r1: 0.79 / 0.76 / 0.00; r2: 0.64 / 0.60 / 0.00; r3: 0.54 / 0.47 / 0.00; r4: 0.59 / 0.52 / 0.00 |
| pd_prio_go+EAGLE3_sync | r1: 0.90 / 0.82 / 0.00; r2: 0.80 / 0.67 / 0.00; r3: 0.71 / 0.53 / 0.00; r4: 0.74 / 0.58 / 0.00 |
