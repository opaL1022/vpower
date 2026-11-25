TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.44 ms; TTFT_solo at L = 511: 19 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | 22.32 | 22.03 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | 19.43 | <18 |
| pd_prio_go+ngram | 20.04 | <16 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | 20.23 | 18.54 |
| pd_prio_go+ngram | >=28 | <16 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | <18 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <22 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | 19.00 | <18 |
| pd_prio_go+ngram | <16 | <16 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | 29.00 | <22 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | >=26 | >=26 |
| pd_prio_go+ngram | >=28 | >=28 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| chunk4096 | r22: 1.00 / 0.00 / 0.00; r24: 0.38 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00; r28: 0.30 / 0.00 / 0.00; r30: 0.26 / 0.00 / 0.00 |
| chunk4096+ngram | r20: 0.64 / 0.04 / 0.00; r24: 0.31 / 0.04 / 0.00; r28: 0.27 / 0.02 / 0.00; r32: 0.23 / 0.01 / 0.00; r36: 0.19 / 0.00 / 0.00 |
| pd_prio_go | r18: 0.96 / 0.01 / 0.00; r20: 0.87 / 0.00 / 0.00; r22: 0.72 / 0.00 / 0.00; r24: 0.62 / 0.00 / 0.00; r26: 0.40 / 0.00 / 0.00 |
| pd_prio_go+ngram | r16: 0.97 / 0.61 / 0.00; r19: 0.92 / 0.84 / 0.00; r22: 0.85 / 0.84 / 0.00; r25: 0.83 / 0.86 / 0.00; r28: 0.69 / 0.78 / 0.00 |
