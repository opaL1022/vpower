TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.49 | 15.05 |
| mixed4096+EAGLE3 | 18.47 | 18.02 |
| pd_prio_go | 12.88 | 10.73 |
| pd_prio_go+EAGLE3 | 14.17 | 8.67 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.01 | 2.55 |
| mixed4096+EAGLE3 | 8.67 | 6.00 |
| pd_prio_go | 3.26 | 2.58 |
| pd_prio_go+EAGLE3 | 8.94 | 6.50 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.14 | 5.21 |
| mixed4096+EAGLE3 | 9.12 | 8.11 |
| pd_prio_go | 8.32 | 8.02 |
| pd_prio_go+EAGLE3 | 10.68 | 8.27 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 10.21 | 8.22 |
| mixed4096+EAGLE3 | 12.00 | 8.40 |
| pd_prio_go | 12.48 | 11.10 |
| pd_prio_go+EAGLE3 | 14.77 | 9.22 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.15 | 1.02 |
| mixed4096+EAGLE3 | 2.75 | 2.52 |
| pd_prio_go | 8.30 | 8.03 |
| pd_prio_go+EAGLE3 | 8.60 | 8.06 |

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
| pd_prio_go+EAGLE3 | 11.00 | 3.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| mixed4096+EAGLE3 | 12.50 | 3.75 |
| pd_prio_go | 11.50 | 9.50 |
| pd_prio_go+EAGLE3 | 17.00 | 11.00 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | 11.00 |
| mixed4096+EAGLE3 | 17.50 | 12.50 |
| pd_prio_go | >=15 | >=15 |
| pd_prio_go+EAGLE3 | >=22 | 17.00 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.63 / 0.00 / 0.00; r18: 0.28 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.20 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.79 / 0.03 / 0.00; r20: 0.76 / 0.01 / 0.00; r21: 0.33 / 0.01 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r11: 0.99 / 0.10 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.89 / 0.02 / 0.00; r14: 0.87 / 0.01 / 0.00; r15: 0.75 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r14: 0.91 / 0.78 / 0.00; r16: 0.78 / 0.45 / 0.00; r18: 0.49 / 0.22 / 0.00; r20: 0.27 / 0.10 / 0.00; r22: 0.04 / 0.02 / 0.00 |
