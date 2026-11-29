TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 36 ms, 2046: 37 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.56 | <0.5 |
| mixed4096+EAGLE3 | 2.32 | <0.5 |
| pd_prio_go | 1.24 | <0.5 |
| pd_prio_go+EAGLE3 | <0.5 | <0.5 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.5 | <0.5 |
| mixed4096+EAGLE3 | <0.5 | <0.5 |
| pd_prio_go | <0.5 | <0.5 |
| pd_prio_go+EAGLE3 | <0.5 | <0.5 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.5 | <0.5 |
| mixed4096+EAGLE3 | <0.5 | <0.5 |
| pd_prio_go | 1.29 | <0.5 |
| pd_prio_go+EAGLE3 | <0.5 | <0.5 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.25 | 1.12 |
| mixed4096+EAGLE3 | 2.17 | <0.5 |
| pd_prio_go | 1.57 | <0.5 |
| pd_prio_go+EAGLE3 | 1.85 | <0.5 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.5 | <0.5 |
| mixed4096+EAGLE3 | <0.5 | <0.5 |
| pd_prio_go | 1.07 | <0.5 |
| pd_prio_go+EAGLE3 | <0.5 | <0.5 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <0.5 | <0.5 |
| mixed4096+EAGLE3 | 1.50 | <0.5 |
| pd_prio_go | <0.5 | <0.5 |
| pd_prio_go+EAGLE3 | 1.50 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.50 | <0.5 |
| mixed4096+EAGLE3 | >=4 | <0.5 |
| pd_prio_go | 1.50 | <0.5 |
| pd_prio_go+EAGLE3 | 3.50 | <0.5 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | <0.5 |
| mixed4096+EAGLE3 | >=4 | <0.5 |
| pd_prio_go | >=4 | 1.50 |
| pd_prio_go+EAGLE3 | >=4 | 1.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | 1.50 |
| mixed4096+EAGLE3 | >=4 | 1.50 |
| pd_prio_go | >=4 | >=4 |
| pd_prio_go+EAGLE3 | >=4 | >=4 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 0.98 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.95 / 0.71 / 0.00; r3: 0.86 / 0.61 / 0.00; r4: 0.78 / 0.42 / 0.00 |
| mixed4096+EAGLE3 | r0.5: 0.96 / 0.87 / 0.00; r1: 1.00 / 1.00 / 1.00; r2: 0.93 / 0.80 / 0.00; r3: 0.84 / 0.68 / 0.00; r4: 0.76 / 0.49 / 0.00 |
| pd_prio_go | r0.5: 0.92 / 0.90 / 0.92; r1: 0.97 / 1.00 / 0.97; r2: 0.67 / 0.66 / 0.00; r3: 0.65 / 0.63 / 0.00; r4: 0.55 / 0.46 / 0.00 |
| pd_prio_go+EAGLE3 | r0.5: 0.90 / 0.89 / 0.90; r1: 1.00 / 1.00 / 1.00; r2: 0.75 / 0.75 / 0.00; r3: 0.69 / 0.66 / 0.00; r4: 0.57 / 0.53 / 0.00 |
