TBT mode: step (merged deliveries)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.49 | 15.05 |
| mixed4096+EAGLE3 | 18.36 | 18.01 |
| pd_prio_go | 12.08 | 8.62 |
| pd_prio_go+EAGLE3 | 11.31 | 8.33 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.01 | 2.55 |
| mixed4096+EAGLE3 | 8.70 | 5.86 |
| pd_prio_go | 3.26 | 2.58 |
| pd_prio_go+EAGLE3 | 8.91 | 7.25 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.09 | 5.21 |
| mixed4096+EAGLE3 | 9.09 | 8.11 |
| pd_prio_go | 8.31 | 8.01 |
| pd_prio_go+EAGLE3 | 10.36 | 8.24 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 10.20 | 8.22 |
| mixed4096+EAGLE3 | 11.63 | 8.36 |
| pd_prio_go | 12.12 | 8.77 |
| pd_prio_go+EAGLE3 | 12.41 | 8.44 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.15 | 1.02 |
| mixed4096+EAGLE3 | 1.15 | 1.02 |
| pd_prio_go | 8.30 | 8.03 |
| pd_prio_go+EAGLE3 | 5.30 | 5.03 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.75 | <1 |
| mixed4096+EAGLE3 | 1.75 | <1 |
| pd_prio_go | 3.75 | <1 |
| pd_prio_go+EAGLE3 | 1.75 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| mixed4096+EAGLE3 | 6.50 | <1 |
| pd_prio_go | 3.75 | 3.75 |
| pd_prio_go+EAGLE3 | 3.75 | 1.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| mixed4096+EAGLE3 | 6.50 | 1.75 |
| pd_prio_go | 11.50 | 9.50 |
| pd_prio_go+EAGLE3 | 11.00 | 6.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | 11.00 |
| mixed4096+EAGLE3 | 12.50 | 12.50 |
| pd_prio_go | >=15 | >=15 |
| pd_prio_go+EAGLE3 | 19.00 | 17.00 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.64 / 0.00 / 0.00; r18: 0.32 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.73 / 0.02 / 0.00; r20: 0.62 / 0.01 / 0.00; r21: 0.26 / 0.00 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.95 / 0.09 / 0.00; r12: 0.92 / 0.04 / 0.00; r13: 0.72 / 0.02 / 0.00; r14: 0.74 / 0.01 / 0.00; r15: 0.47 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r14: 0.82 / 0.75 / 0.00; r16: 0.53 / 0.35 / 0.00; r18: 0.14 / 0.07 / 0.00; r20: 0.05 / 0.04 / 0.00; r22: 0.03 / 0.02 / 0.00 |
