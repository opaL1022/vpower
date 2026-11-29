TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.51 | 15.05 |
| pd_prio_go | 12.76 | 10.50 |
| native_pd_mps50 | 8.08 | 3.36 |
| native_pd_timeslice | 6.32 | 2.50 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.03 | 2.55 |
| pd_prio_go | 3.24 | 2.57 |
| native_pd_mps50 | 2.50 | 1.15 |
| native_pd_timeslice | 2.73 | 1.50 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.20 | 5.22 |
| pd_prio_go | 8.29 | 7.25 |
| native_pd_mps50 | 5.17 | 3.76 |
| native_pd_timeslice | 5.07 | 2.79 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 10.54 | 8.25 |
| pd_prio_go | 12.41 | 11.11 |
| native_pd_mps50 | 8.36 | 4.63 |
| native_pd_timeslice | 8.34 | 5.41 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.15 | 1.02 |
| pd_prio_go | 8.30 | 8.03 |
| native_pd_mps50 | 8.04 | 3.36 |
| native_pd_timeslice | 3.60 | 2.50 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.75 | 1.75 |
| pd_prio_go | 3.75 | <1 |
| native_pd_mps50 | 1.75 | <1 |
| native_pd_timeslice | 3.00 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| pd_prio_go | 3.75 | 3.75 |
| native_pd_mps50 | 4.25 | 3.00 |
| native_pd_timeslice | 4.25 | 1.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| pd_prio_go | 11.50 | 9.50 |
| native_pd_mps50 | 11.00 | 9.00 |
| native_pd_timeslice | 5.75 | 4.25 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | 11.00 |
| pd_prio_go | >=15 | >=15 |
| native_pd_mps50 | >=12 | >=12 |
| native_pd_timeslice | >=12 | >=12 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.69 / 0.00 / 0.00; r18: 0.39 / 0.00 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.99 / 0.09 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.73 / 0.01 / 0.00 |
| native_pd_mps50 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.99 / 1.00 / 0.99; r5: 0.95 / 0.95 / 0.95; r6.5: 0.93 / 0.50 / 0.93; r8: 0.92 / 0.40 / 0.92; r10: 0.49 / 0.03 / 0.00; r12: 0.29 / 0.01 / 0.00 |
| native_pd_timeslice | r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 0.99 / 0.99; r3.5: 0.96 / 0.98 / 0.96; r5: 0.96 / 0.93 / 0.00; r6.5: 0.89 / 0.32 / 0.00; r8: 0.89 / 0.16 / 0.00; r10: 0.70 / 0.02 / 0.00; r12: 0.55 / 0.00 / 0.00 |
