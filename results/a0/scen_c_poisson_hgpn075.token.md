TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 146 ms, 8187: 146 ms, 8188: 146 ms, 8189: 147 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.17 | 3.02 |
| mixed4096+EAGLE3 | 3.90 | 3.76 |
| pd_prio_go | 3.39 | <3 |
| pd_prio_go+EAGLE3_sync | 4.18 | 3.86 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <2.75 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <2.75 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.76 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | 3.07 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <2.75 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <2.75 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <2.75 | <2.75 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | <2.75 |
| mixed4096+EAGLE3 | 3.62 | <3.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <3.75 | <3.75 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | <2.75 |
| mixed4096+EAGLE3 | 3.62 | <3.5 |
| pd_prio_go | >=3.75 | 3.12 |
| pd_prio_go+EAGLE3_sync | 4.12 | <3.75 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r2.75: 1.00 / 0.64 / 0.00; r3: 1.00 / 0.33 / 0.00; r3.25: 0.85 / 0.27 / 0.00; r3.5: 0.91 / 0.18 / 0.00 |
| mixed4096+EAGLE3 | r3.5: 1.00 / 0.72 / 0.00; r3.75: 0.99 / 0.49 / 0.00; r4: 0.84 / 0.44 / 0.00; r4.25: 0.93 / 0.35 / 0.00 |
| pd_prio_go | r3: 0.98 / 0.64 / 0.00; r3.25: 0.98 / 0.31 / 0.00; r3.5: 0.84 / 0.27 / 0.00; r3.75: 0.92 / 0.19 / 0.00 |
| pd_prio_go+EAGLE3_sync | r3.75: 1.00 / 0.66 / 0.00; r4: 0.98 / 0.41 / 0.00; r4.25: 0.87 / 0.40 / 0.00; r4.5: 0.94 / 0.30 / 0.00 |
