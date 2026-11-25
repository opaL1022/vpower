TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.60 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.48 | 15.05 |
| mixed4096+EAGLE3 | 18.36 | 18.00 |
| pd_prio_go | 12.70 | 10.31 |
| pd_prio_go+EAGLE3 | 10.85 | 8.28 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.01 | 2.55 |
| mixed4096+EAGLE3 | 8.73 | 6.00 |
| pd_prio_go | 3.21 | 2.57 |
| pd_prio_go+EAGLE3 | 8.74 | 5.86 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.09 | 5.21 |
| mixed4096+EAGLE3 | 9.09 | 8.11 |
| pd_prio_go | 8.29 | 7.25 |
| pd_prio_go+EAGLE3 | 9.65 | 8.16 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 10.43 | 8.24 |
| mixed4096+EAGLE3 | 11.53 | 8.35 |
| pd_prio_go | 12.38 | 11.00 |
| pd_prio_go+EAGLE3 | 12.30 | 8.43 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.15 | 1.02 |
| mixed4096+EAGLE3 | 2.75 | 2.52 |
| pd_prio_go | 8.30 | 8.03 |
| pd_prio_go+EAGLE3 | 8.80 | 8.08 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.75 | <1 |
| mixed4096+EAGLE3 | 3.75 | 1.75 |
| pd_prio_go | 3.75 | <1 |
| pd_prio_go+EAGLE3 | 6.50 | 1.75 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 6.50 | 1.75 |
| mixed4096+EAGLE3 | 12.50 | 3.75 |
| pd_prio_go | 3.75 | 3.75 |
| pd_prio_go+EAGLE3 | 12.00 | 3.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| mixed4096+EAGLE3 | 12.50 | 3.75 |
| pd_prio_go | 11.50 | 9.50 |
| pd_prio_go+EAGLE3 | 18.25 | 12.00 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | 11.00 |
| mixed4096+EAGLE3 | 17.50 | 12.50 |
| pd_prio_go | >=15 | >=15 |
| pd_prio_go+EAGLE3 | >=22 | 18.25 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.79 / 0.00 / 0.00; r17: 0.64 / 0.00 / 0.00; r18: 0.31 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.73 / 0.02 / 0.00; r20: 0.68 / 0.01 / 0.00; r21: 0.28 / 0.01 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.99 / 0.08 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.72 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r16: 0.72 / 0.52 / 0.00; r17.5: 0.43 / 0.18 / 0.00; r19: 0.27 / 0.10 / 0.00; r20.5: 0.16 / 0.07 / 0.00; r22: 0.03 / 0.02 / 0.00 |
