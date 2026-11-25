TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.55 ms; TTFT_solo at L = 511: 19 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 24.43 | 24.03 |
| mixed4096+EAGLE3 | 29.47 | 28.03 |
| pd_prio_go | 19.39 | 15.03 |
| pd_prio_go+EAGLE3 | 17.06 | 14.33 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.33 | 2.03 |
| mixed4096+EAGLE3 | 7.11 | 2.67 |
| pd_prio_go | 2.31 | 2.03 |
| pd_prio_go+EAGLE3 | 6.38 | 2.75 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 9.85 | 9.08 |
| mixed4096+EAGLE3 | 15.17 | 12.00 |
| pd_prio_go | 9.57 | 9.06 |
| pd_prio_go+EAGLE3 | 15.52 | 9.83 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 22.27 | 22.03 |
| mixed4096+EAGLE3 | 26.26 | 15.94 |
| pd_prio_go | 20.35 | 19.67 |
| pd_prio_go+EAGLE3 | 25.83 | 19.96 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 9.50 | 9.05 |
| mixed4096+EAGLE3 | 5.40 | 5.04 |
| pd_prio_go | 14.40 | 14.04 |
| pd_prio_go+EAGLE3 | 14.19 | 14.01 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.50 | <2 |
| mixed4096+EAGLE3 | 3.50 | <2 |
| pd_prio_go | 3.50 | <2 |
| pd_prio_go+EAGLE3 | 3.50 | <2 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.50 | <2 |
| mixed4096+EAGLE3 | 11.50 | 7.00 |
| pd_prio_go | 7.00 | 3.50 |
| pd_prio_go+EAGLE3 | 11.50 | 3.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 18.00 | 11.50 |
| mixed4096+EAGLE3 | 20.00 | 7.00 |
| pd_prio_go | 19.00 | 16.00 |
| pd_prio_go+EAGLE3 | 26.50 | 15.00 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=30 | 25.00 |
| mixed4096+EAGLE3 | >=34 | 27.00 |
| pd_prio_go | >=26 | >=26 |
| pd_prio_go+EAGLE3 | >=28 | >=28 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.41 / 0.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.38 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 0.00; r14: 1.00 / 0.98 / 0.00; r26: 1.00 / 0.13 / 0.00; r28: 0.99 / 0.09 / 0.00; r30: 0.87 / 0.08 / 0.00; r32: 0.72 / 0.07 / 0.00; r34: 0.40 / 0.02 / 0.00 |
| pd_prio_go | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.12 / 1.00; r18: 0.96 / 0.01 / 0.00; r20: 0.87 / 0.01 / 0.00; r22: 0.73 / 0.00 / 0.00; r24: 0.65 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00 |
| pd_prio_go+EAGLE3 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.96 / 1.00; r16: 0.96 / 0.88 / 0.00; r19: 0.80 / 0.53 / 0.00; r22: 0.65 / 0.37 / 0.00; r25: 0.54 / 0.25 / 0.00; r28: 0.35 / 0.09 / 0.00 |
