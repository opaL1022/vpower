TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 147 ms, 8189: 148 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 8.30 | 3.12 |
| pd_prio_go | 5.39 | 1.00 |
| pd_prio_go+chunk4096 | 4.79 | <1 |
| pd_prio_go+chunk4096+SJF | 7.69 | 4.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.49 | 1.20 |
| pd_prio_go | 2.58 | 1.25 |
| pd_prio_go+chunk4096 | 2.55 | 1.15 |
| pd_prio_go+chunk4096+SJF | 2.62 | 1.25 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 4.42 | 3.00 |
| pd_prio_go | 4.52 | 1.75 |
| pd_prio_go+chunk4096 | 4.29 | 1.75 |
| pd_prio_go+chunk4096+SJF | 4.63 | 3.11 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 5.93 | 4.22 |
| pd_prio_go | 6.01 | 3.67 |
| pd_prio_go+chunk4096 | 5.62 | 3.33 |
| pd_prio_go+chunk4096+SJF | 6.34 | 5.11 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.09 | 2.00 |
| pd_prio_go | 4.02 | 1.00 |
| pd_prio_go+chunk4096 | 4.04 | <1 |
| pd_prio_go+chunk4096+SJF | 4.09 | 4.00 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.50 | <1 |
| pd_prio_go | 2.50 | <1 |
| pd_prio_go+chunk4096 | 2.50 | <1 |
| pd_prio_go+chunk4096+SJF | 2.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 5.75 | 2.50 |
| pd_prio_go | 4.25 | <1 |
| pd_prio_go+chunk4096 | 4.50 | 1.50 |
| pd_prio_go+chunk4096+SJF | 4.50 | 1.50 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 7.25 | 2.50 |
| pd_prio_go | 6.00 | 4.25 |
| pd_prio_go+chunk4096 | 5.75 | 4.50 |
| pd_prio_go+chunk4096+SJF | 5.75 | 4.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=9.5 | 3.50 |
| pd_prio_go | >=7.5 | >=7.5 |
| pd_prio_go+chunk4096 | >=9.5 | >=9.5 |
| pd_prio_go+chunk4096+SJF | >=9.5 | >=9.5 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.39 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00 |
| pd_prio_go | r1: 0.99 / 1.00 / 0.99; r2: 0.97 / 0.99 / 0.97; r3: 0.96 / 0.98 / 0.96; r4: 0.94 / 0.94 / 0.94; r4.5: 0.93 / 0.90 / 0.00; r5.5: 0.90 / 0.81 / 0.00; r6.5: 0.86 / 0.43 / 0.00; r7.5: 0.81 / 0.14 / 0.00 |
| pd_prio_go+chunk4096 | r1: 0.99 / 1.00 / 0.99; r2: 0.96 / 0.99 / 0.96; r3: 0.95 / 0.96 / 0.95; r4: 0.94 / 0.93 / 0.94; r5: 0.89 / 0.83 / 0.00; r6.5: 0.83 / 0.46 / 0.00; r8: 0.73 / 0.03 / 0.00; r9.5: 0.62 / 0.01 / 0.00 |
| pd_prio_go+chunk4096+SJF | r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 1.00; r3: 1.00 / 0.99 / 1.00; r4: 0.99 / 0.96 / 0.99; r5: 0.99 / 0.86 / 0.00; r6.5: 0.96 / 0.48 / 0.00; r8: 0.88 / 0.04 / 0.00; r9.5: 0.83 / 0.01 / 0.00 |
