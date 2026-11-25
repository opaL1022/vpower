TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.59 ms; TTFT_solo at L = 2045: 36 ms, 2046: 37 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.51 | 15.05 |
| mixed4096+EAGLE3 | 18.55 | 18.05 |
| pd_prio_go | 12.33 | 8.83 |
| pd_prio_go+EAGLE3 | 11.00 | 8.30 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.02 | 2.55 |
| mixed4096+EAGLE3 | 8.76 | 6.20 |
| pd_prio_go | 3.21 | 2.57 |
| pd_prio_go+EAGLE3 | 8.78 | 6.29 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.37 | 5.24 |
| mixed4096+EAGLE3 | 9.16 | 8.12 |
| pd_prio_go | 8.31 | 8.01 |
| pd_prio_go+EAGLE3 | 9.69 | 8.17 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 10.52 | 8.25 |
| mixed4096+EAGLE3 | 12.97 | 8.50 |
| pd_prio_go | 12.29 | 9.25 |
| pd_prio_go+EAGLE3 | 12.40 | 8.44 |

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
| mixed4096 | 11.00 | 1.75 |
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
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.87 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.69 / 0.00 / 0.00; r18: 0.35 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.23 / 0.00; r18: 1.00 / 0.06 / 0.00; r19: 0.82 / 0.03 / 0.00; r20: 0.94 / 0.03 / 0.00; r21: 0.55 / 0.01 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.96 / 0.09 / 0.00; r12: 0.94 / 0.04 / 0.00; r13: 0.82 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.66 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r16: 0.73 / 0.53 / 0.00; r17.5: 0.44 / 0.21 / 0.00; r19: 0.29 / 0.11 / 0.00; r20.5: 0.17 / 0.08 / 0.00; r22: 0.03 / 0.02 / 0.00 |
