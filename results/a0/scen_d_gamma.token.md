TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.53 ms; TTFT_solo at L = 511: 18 ms, 8187: 144 ms, 8188: 145 ms, 8189: 146 ms, 8190: 147 ms, 8191: 149 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | <1 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | <1 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <1 | <1 |
| mixed4096+EAGLE3 | 2.50 | <1 |
| pd_prio_go | <1 | <1 |
| pd_prio_go+EAGLE3_sync | 1.50 | <1 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | <1 |
| mixed4096+EAGLE3 | >=4 | <1 |
| pd_prio_go | >=4 | <1 |
| pd_prio_go+EAGLE3_sync | >=4 | <1 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=4 | <1 |
| mixed4096+EAGLE3 | >=4 | <1 |
| pd_prio_go | >=4 | 1.50 |
| pd_prio_go+EAGLE3_sync | >=4 | 1.50 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r1: 0.65 / 0.51 / 0.00; r2: 0.59 / 0.37 / 0.00; r3: 0.62 / 0.28 / 0.00; r4: 0.60 / 0.29 / 0.00 |
| mixed4096+EAGLE3 | r1: 0.64 / 0.57 / 0.00; r2: 0.58 / 0.47 / 0.00; r3: 0.61 / 0.43 / 0.00; r4: 0.57 / 0.42 / 0.00 |
| pd_prio_go | r1: 0.58 / 0.51 / 0.00; r2: 0.49 / 0.38 / 0.00; r3: 0.52 / 0.30 / 0.00; r4: 0.51 / 0.30 / 0.00 |
| pd_prio_go+EAGLE3_sync | r1: 0.59 / 0.51 / 0.00; r2: 0.53 / 0.42 / 0.00; r3: 0.55 / 0.39 / 0.00; r4: 0.52 / 0.37 / 0.00 |
