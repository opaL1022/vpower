TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.56 ms; TTFT_solo at L = 511: 19 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 24.43 | 24.03 |
| mixed4096+EAGLE3 | 29.92 | 28.12 |
| pd_prio_go | 20.97 | 16.86 |
| pd_prio_go+EAGLE3 | 16.92 | 14.29 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.32 | 2.03 |
| mixed4096+EAGLE3 | 6.90 | 2.67 |
| pd_prio_go | 2.32 | 2.03 |
| pd_prio_go+EAGLE3 | 6.39 | 2.69 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 9.86 | 9.09 |
| mixed4096+EAGLE3 | 15.23 | 12.75 |
| pd_prio_go | 9.58 | 9.06 |
| pd_prio_go+EAGLE3 | 15.34 | 10.36 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 22.27 | 22.03 |
| mixed4096+EAGLE3 | 26.49 | 17.24 |
| pd_prio_go | 20.45 | 20.04 |
| pd_prio_go+EAGLE3 | 25.75 | 19.75 |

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
| mixed4096 | >=30 | 27.00 |
| mixed4096+EAGLE3 | >=34 | 27.00 |
| pd_prio_go | >=26 | >=26 |
| pd_prio_go+EAGLE3 | >=28 | >=28 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.42 / 0.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.37 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 0.00; r14: 1.00 / 0.99 / 0.00; r26: 1.00 / 0.14 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.90 / 0.08 / 0.00; r32: 0.75 / 0.08 / 0.00; r34: 0.44 / 0.03 / 0.00 |
| pd_prio_go | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.14 / 1.00; r18: 0.99 / 0.01 / 0.00; r20: 0.94 / 0.01 / 0.00; r22: 0.85 / 0.00 / 0.00; r24: 0.78 / 0.00 / 0.00; r26: 0.58 / 0.00 / 0.00 |
| pd_prio_go+EAGLE3 | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.96 / 1.00; r16: 0.95 / 0.87 / 0.00; r19: 0.79 / 0.52 / 0.00; r22: 0.66 / 0.35 / 0.00; r25: 0.51 / 0.21 / 0.00; r28: 0.33 / 0.08 / 0.00 |
