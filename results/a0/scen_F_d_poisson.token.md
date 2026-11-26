TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 146 ms, 8189: 147 ms, 8190: 147 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 8.31 | 1.50 |
| mixed4096+EAGLE3 | 8.18 | 1.00 |
| pd_prio_go | 6.88 | 1.29 |
| pd_prio_go+EAGLE3 | 6.50 | 1.75 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.39 | 1.18 |
| mixed4096+EAGLE3 | 3.95 | 1.20 |
| pd_prio_go | 2.52 | 1.21 |
| pd_prio_go+EAGLE3 | 4.15 | 1.43 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 4.36 | 2.50 |
| mixed4096+EAGLE3 | 5.60 | 3.00 |
| pd_prio_go | 4.48 | 3.00 |
| pd_prio_go+EAGLE3 | 6.08 | 3.33 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 5.81 | 4.20 |
| mixed4096+EAGLE3 | 7.87 | 4.31 |
| pd_prio_go | 6.03 | 4.00 |
| pd_prio_go+EAGLE3 | 9.09 | 5.00 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.09 | 1.50 |
| mixed4096+EAGLE3 | 4.07 | 1.00 |
| pd_prio_go | 4.07 | 1.29 |
| pd_prio_go+EAGLE3 | 4.07 | 1.75 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.50 | <1 |
| mixed4096+EAGLE3 | 3.50 | <1 |
| pd_prio_go | 2.50 | <1 |
| pd_prio_go+EAGLE3 | 3.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| mixed4096+EAGLE3 | 7.25 | 2.50 |
| pd_prio_go | 4.50 | 1.50 |
| pd_prio_go+EAGLE3 | 7.25 | 2.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | 5.75 | 4.50 |
| pd_prio_go+EAGLE3 | >=9.5 | 4.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=9.5 | 3.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | >=9.5 | >=9.5 |
| pd_prio_go+EAGLE3 | >=9.5 | >=9.5 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.35 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.99; r4: 0.96 / 0.96 / 0.96; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.89 / 0.00; r8: 0.91 / 0.72 / 0.00; r9.5: 0.86 / 0.59 / 0.00 |
| pd_prio_go | r1: 1.00 / 1.00 / 1.00; r2: 0.97 / 0.99 / 0.97; r3: 0.98 / 0.99 / 0.98; r4: 0.97 / 0.96 / 0.97; r5: 0.93 / 0.84 / 0.00; r6.5: 0.91 / 0.45 / 0.00; r8: 0.89 / 0.04 / 0.00; r9.5: 0.82 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 1.00 / 1.00 / 1.00; r2: 0.99 / 0.99 / 0.99; r3: 0.97 / 0.99 / 0.97; r4: 0.97 / 0.98 / 0.97; r5: 0.94 / 0.94 / 0.00; r6.5: 0.90 / 0.89 / 0.00; r8: 0.86 / 0.77 / 0.00; r9.5: 0.78 / 0.64 / 0.00 |
