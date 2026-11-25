TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 147 ms, 8189: 147 ms, 8190: 147 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 8.31 | 1.00 |
| mixed4096+EAGLE3 | 8.21 | 1.00 |
| pd_prio_go | 5.45 | 1.00 |
| pd_prio_go+EAGLE3 | 5.10 | 1.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.39 | 1.17 |
| mixed4096+EAGLE3 | 3.90 | 1.20 |
| pd_prio_go | 2.61 | 1.27 |
| pd_prio_go+EAGLE3 | 4.10 | 1.22 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 4.35 | 2.50 |
| mixed4096+EAGLE3 | 5.50 | 3.00 |
| pd_prio_go | 4.55 | 2.00 |
| pd_prio_go+EAGLE3 | 5.75 | 1.60 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 5.77 | 4.17 |
| mixed4096+EAGLE3 | 7.84 | 4.33 |
| pd_prio_go | 6.01 | 3.67 |
| pd_prio_go+EAGLE3 | 7.18 | 4.00 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.09 | 1.00 |
| mixed4096+EAGLE3 | 4.07 | 1.00 |
| pd_prio_go | 4.02 | 1.00 |
| pd_prio_go+EAGLE3 | 4.04 | 1.00 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.50 | <1 |
| mixed4096+EAGLE3 | 2.50 | <1 |
| pd_prio_go | 2.50 | <1 |
| pd_prio_go+EAGLE3 | 3.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| mixed4096+EAGLE3 | 7.25 | 2.50 |
| pd_prio_go | 4.25 | 1.50 |
| pd_prio_go+EAGLE3 | 7.50 | 2.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | 6.00 | 4.25 |
| pd_prio_go+EAGLE3 | >=8 | 4.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=9.5 | 3.50 |
| mixed4096+EAGLE3 | >=9.5 | 4.50 |
| pd_prio_go | >=7.5 | >=7.5 |
| pd_prio_go+EAGLE3 | >=8 | >=8 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.81 / 0.00; r6.5: 0.95 / 0.34 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.99; r4: 0.96 / 0.96 / 0.96; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.88 / 0.00; r8: 0.91 / 0.73 / 0.00; r9.5: 0.87 / 0.60 / 0.00 |
| pd_prio_go | r1: 0.99 / 1.00 / 0.99; r2: 0.97 / 0.99 / 0.97; r3: 0.96 / 0.98 / 0.96; r4: 0.94 / 0.94 / 0.94; r4.5: 0.93 / 0.91 / 0.00; r5.5: 0.90 / 0.81 / 0.00; r6.5: 0.86 / 0.44 / 0.00; r7.5: 0.81 / 0.14 / 0.00 |
| pd_prio_go+EAGLE3 | r1: 0.99 / 1.00 / 0.99; r2: 0.96 / 0.98 / 0.96; r3: 0.96 / 0.99 / 0.96; r4: 0.93 / 0.95 / 0.93; r5: 0.90 / 0.92 / 0.00; r6: 0.87 / 0.89 / 0.00; r7: 0.83 / 0.78 / 0.00; r8: 0.77 / 0.75 / 0.00 |
