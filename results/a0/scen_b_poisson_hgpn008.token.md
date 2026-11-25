TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.52 ms; TTFT_solo at L = 511: 18 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 26.27 | 22.08 |
| mixed4096+EAGLE3 | 29.78 | 29.05 |
| pd_prio_go | 20.90 | 16.78 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <16 | <16 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <16 | <16 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 20.77 | 20.08 |
| mixed4096+EAGLE3 | 26.39 | <26 |
| pd_prio_go | 20.46 | 20.04 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | 16.20 | 16.02 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <16 | <16 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | <16 | <16 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <20 | <20 |
| mixed4096+EAGLE3 | <26 | <26 |
| pd_prio_go | 19.00 | 17.00 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 30.50 | 27.50 |
| mixed4096+EAGLE3 | >=38 | 27.50 |
| pd_prio_go | >=28 | >=28 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r20: 1.00 / 0.01 / 0.00; r22: 0.99 / 0.00 / 0.00; r24: 0.92 / 0.00 / 0.00; r26: 0.95 / 0.00 / 0.00; r29: 0.34 / 0.00 / 0.00; r32: 0.34 / 0.00 / 0.00; r35: 0.26 / 0.00 / 0.00; r38: 0.26 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r26: 1.00 / 0.11 / 0.00; r29: 1.00 / 0.09 / 0.00; r32: 0.62 / 0.07 / 0.00; r35: 0.42 / 0.06 / 0.00; r38: 0.28 / 0.01 / 0.00 |
| pd_prio_go | r16: 1.00 / 0.02 / 1.00; r18: 0.98 / 0.01 / 0.00; r20: 0.96 / 0.00 / 0.00; r22: 0.83 / 0.00 / 0.00; r24: 0.70 / 0.00 / 0.00; r26: 0.46 / 0.00 / 0.00; r28: 0.27 / 0.00 / 0.00 |
