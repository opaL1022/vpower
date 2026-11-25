TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.59 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 16.21 | 16.02 |
| mixed4096+EAGLE3 | 19.48 | 17.14 |
| pd_prio_go | 12.81 | 10.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | <9 | <9 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | <9 | <9 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | 12.44 | 11.17 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | <9 | <9 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | <9 | <9 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | <9 | <9 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | <16 | <16 |
| pd_prio_go | 11.50 | <9 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <16 | <16 |
| mixed4096+EAGLE3 | 16.50 | <16 |
| pd_prio_go | >=15 | >=15 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r16: 1.00 / 0.01 / 0.00; r17: 0.53 / 0.00 / 0.00; r18: 0.45 / 0.00 / 0.00; r19: 0.27 / 0.00 / 0.00; r20: 0.12 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r16: 1.00 / 0.35 / 0.00; r17: 1.00 / 0.10 / 0.00; r18: 0.94 / 0.06 / 0.00; r19: 0.99 / 0.07 / 0.00; r20: 0.80 / 0.01 / 0.00 |
| pd_prio_go | r9: 1.00 / 0.57 / 0.00; r10: 0.99 / 0.17 / 0.00; r11: 0.98 / 0.09 / 0.00; r12: 0.97 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.73 / 0.01 / 0.00 |
