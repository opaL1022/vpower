TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.46 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 147 ms, 8189: 147 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 8.31 | 1.00 |
| mixed4096+EAGLE3 | 8.24 | 1.00 |
| pd_prio_go | 7.85 | 4.17 |
| pd_prio_go+EAGLE3 | 7.69 | 4.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.37 | 1.15 |
| mixed4096+EAGLE3 | 3.81 | 1.17 |
| pd_prio_go | 2.53 | 1.25 |
| pd_prio_go+EAGLE3 | 4.19 | 1.43 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 4.38 | 2.50 |
| mixed4096+EAGLE3 | 5.33 | 3.00 |
| pd_prio_go | 4.58 | 3.14 |
| pd_prio_go+EAGLE3 | 6.72 | 3.50 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 5.82 | 4.33 |
| mixed4096+EAGLE3 | 7.70 | 4.31 |
| pd_prio_go | 6.20 | 5.02 |
| pd_prio_go+EAGLE3 | >=9.5 | 6.69 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.09 | 1.00 |
| mixed4096+EAGLE3 | 4.07 | 1.00 |
| pd_prio_go | 4.09 | 4.00 |
| pd_prio_go+EAGLE3 | 4.09 | 4.00 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.50 | <1 |
| mixed4096+EAGLE3 | 2.50 | <1 |
| pd_prio_go | 2.50 | <1 |
| pd_prio_go+EAGLE3 | 2.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 1.50 |
| mixed4096+EAGLE3 | 7.25 | 2.50 |
| pd_prio_go | 4.50 | 1.50 |
| pd_prio_go+EAGLE3 | 7.25 | 2.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 7.25 | 2.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | 5.75 | 4.50 |
| pd_prio_go+EAGLE3 | >=9.5 | 4.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=9.5 | 3.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | >=9.5 | 8.75 |
| pd_prio_go+EAGLE3 | >=9.5 | >=9.5 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.36 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.99; r4: 0.97 / 0.96 / 0.97; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.87 / 0.00; r8: 0.91 / 0.71 / 0.00; r9.5: 0.86 / 0.57 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 1.00; r3: 1.00 / 0.99 / 1.00; r4: 0.99 / 0.97 / 0.99; r5: 0.97 / 0.85 / 0.00; r6.5: 0.96 / 0.45 / 0.00; r8: 0.89 / 0.04 / 0.00; r9.5: 0.84 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 0.99 / 1.00; r3: 1.00 / 0.99 / 1.00; r4: 0.99 / 0.99 / 0.99; r5: 0.98 / 0.95 / 0.00; r6.5: 0.96 / 0.92 / 0.00; r8: 0.88 / 0.77 / 0.00; r9.5: 0.82 / 0.64 / 0.00 |
