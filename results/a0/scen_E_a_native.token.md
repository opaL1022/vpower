TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 15.43 | 15.04 |
| pd_prio_go | 12.35 | 8.94 |
| mixed4096+EAGLE3 | 18.42 | 18.01 |
| pd_prio_go+EAGLE3 | 10.71 | 8.27 |
| native_pd_timeslice | 6.38 | 2.50 |
| native_pd_mps50 | 6.42 | 2.94 |
| native_pd_timeslice+EAGLE3 | 8.67 | 5.25 |
| native_pd_mps50+EAGLE3 | 6.28 | 2.96 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.99 | 2.55 |
| pd_prio_go | 3.24 | 2.57 |
| mixed4096+EAGLE3 | 8.76 | 6.50 |
| pd_prio_go+EAGLE3 | 8.76 | 6.29 |
| native_pd_timeslice | 2.77 | 1.56 |
| native_pd_mps50 | 2.50 | 1.15 |
| native_pd_timeslice+EAGLE3 | 5.33 | 3.17 |
| native_pd_mps50+EAGLE3 | 5.81 | 3.59 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 6.91 | 5.19 |
| pd_prio_go | 8.31 | 8.01 |
| mixed4096+EAGLE3 | 9.08 | 8.11 |
| pd_prio_go+EAGLE3 | 9.53 | 8.15 |
| native_pd_timeslice | 5.11 | 3.69 |
| native_pd_mps50 | 5.17 | 3.78 |
| native_pd_timeslice+EAGLE3 | 7.80 | 5.00 |
| native_pd_mps50+EAGLE3 | 7.06 | 5.00 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 9.73 | 8.17 |
| pd_prio_go | 12.31 | 9.43 |
| mixed4096+EAGLE3 | 11.49 | 8.35 |
| pd_prio_go+EAGLE3 | 11.92 | 8.39 |
| native_pd_timeslice | 8.28 | 5.16 |
| native_pd_mps50 | 8.26 | 5.41 |
| native_pd_timeslice+EAGLE3 | 8.96 | 6.71 |
| native_pd_mps50+EAGLE3 | 8.41 | 5.56 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.15 | 1.02 |
| pd_prio_go | 8.30 | 8.03 |
| mixed4096+EAGLE3 | 2.75 | 2.52 |
| pd_prio_go+EAGLE3 | 8.80 | 8.08 |
| native_pd_timeslice | 3.62 | 2.50 |
| native_pd_mps50 | 6.42 | 2.94 |
| native_pd_timeslice+EAGLE3 | 5.15 | 5.01 |
| native_pd_mps50+EAGLE3 | 6.28 | 2.96 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.75 | 1.75 |
| pd_prio_go | 3.75 | <1 |
| mixed4096+EAGLE3 | 3.75 | 1.75 |
| pd_prio_go+EAGLE3 | 6.50 | 1.75 |
| native_pd_timeslice | 3.00 | <1 |
| native_pd_mps50 | 1.75 | <1 |
| native_pd_timeslice+EAGLE3 | 4.25 | <1 |
| native_pd_mps50+EAGLE3 | 4.25 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| pd_prio_go | 3.75 | 3.75 |
| mixed4096+EAGLE3 | 12.50 | 3.75 |
| pd_prio_go+EAGLE3 | 12.00 | 3.75 |
| native_pd_timeslice | 4.25 | 1.75 |
| native_pd_mps50 | 4.25 | 3.00 |
| native_pd_timeslice+EAGLE3 | 9.00 | 3.00 |
| native_pd_mps50+EAGLE3 | 9.00 | 3.00 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 11.00 | 1.75 |
| pd_prio_go | 11.50 | 9.50 |
| mixed4096+EAGLE3 | 12.50 | 3.75 |
| pd_prio_go+EAGLE3 | 18.25 | 12.00 |
| native_pd_timeslice | 5.75 | 4.25 |
| native_pd_mps50 | >=12 | 9.00 |
| native_pd_timeslice+EAGLE3 | >=12 | 5.75 |
| native_pd_mps50+EAGLE3 | >=12 | 9.00 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 14.50 | 11.00 |
| pd_prio_go | >=15 | >=15 |
| mixed4096+EAGLE3 | 17.50 | 12.50 |
| pd_prio_go+EAGLE3 | >=22 | 18.25 |
| native_pd_timeslice | >=12 | >=12 |
| native_pd_mps50 | >=12 | >=12 |
| native_pd_timeslice+EAGLE3 | >=12 | 9.00 |
| native_pd_mps50+EAGLE3 | >=12 | >=12 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.84 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.77 / 0.00 / 0.00; r17: 0.61 / 0.00 / 0.00; r18: 0.17 / 0.00 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.97 / 0.09 / 0.00; r12: 0.94 / 0.04 / 0.00; r13: 0.83 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.65 / 0.01 / 0.00 |
| mixed4096+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.06 / 0.00; r19: 0.77 / 0.03 / 0.00; r20: 0.78 / 0.01 / 0.00; r21: 0.29 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r16: 0.70 / 0.48 / 0.00; r17.5: 0.43 / 0.20 / 0.00; r19: 0.26 / 0.09 / 0.00; r20.5: 0.14 / 0.07 / 0.00; r22: 0.03 / 0.02 / 0.00 |
| native_pd_timeslice | r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 1.00 / 0.99; r3.5: 0.98 / 1.00 / 0.98; r5: 0.98 / 0.94 / 0.00; r6.5: 0.89 / 0.36 / 0.00; r8: 0.88 / 0.21 / 0.00; r10: 0.68 / 0.02 / 0.00; r12: 0.57 / 0.00 / 0.00 |
| native_pd_mps50 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.98 / 1.00 / 0.98; r5: 0.96 / 0.95 / 0.96; r6.5: 0.90 / 0.49 / 0.90; r8: 0.88 / 0.40 / 0.88; r10: 0.51 / 0.03 / 0.00; r12: 0.30 / 0.01 / 0.00 |
| native_pd_timeslice+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 1.00 / 0.99; r3.5: 0.99 / 0.99 / 0.99; r5: 1.00 / 0.99 / 1.00; r6.5: 0.96 / 0.94 / 0.00; r8: 0.94 / 0.89 / 0.00; r10: 0.83 / 0.53 / 0.00; r12: 0.69 / 0.27 / 0.00 |
| native_pd_mps50+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.98 / 1.00 / 0.98; r5: 0.98 / 0.99 / 0.98; r6.5: 0.89 / 0.92 / 0.89; r8: 0.83 / 0.86 / 0.83; r10: 0.52 / 0.54 / 0.00; r12: 0.32 / 0.30 / 0.00 |
