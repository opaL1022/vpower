TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.53 ms; TTFT_solo at L = 511: 19 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | 22.32 | 22.02 |
| chunk4096+ngram | <20 | <20 |
| pd_prio_go | 20.53 | <18 |
| pd_prio_go+ngram | 23.61 | <16 |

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
| pd_prio_go | 20.38 | 20.02 |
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
| chunk4096 | r22: 1.00 / 0.00 / 0.00; r24: 0.39 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00; r28: 0.29 / 0.00 / 0.00; r30: 0.26 / 0.00 / 0.00 |
| chunk4096+ngram | r20: 0.65 / 0.03 / 0.00; r24: 0.32 / 0.05 / 0.00; r28: 0.28 / 0.02 / 0.00; r32: 0.25 / 0.01 / 0.00; r36: 0.20 / 0.01 / 0.00 |
| pd_prio_go | r18: 0.99 / 0.01 / 0.00; r20: 0.93 / 0.01 / 0.00; r22: 0.82 / 0.00 / 0.00; r24: 0.77 / 0.00 / 0.00; r26: 0.56 / 0.00 / 0.00 |
| pd_prio_go+ngram | r16: 0.99 / 0.61 / 0.00; r19: 0.97 / 0.84 / 0.00; r22: 0.92 / 0.84 / 0.00; r25: 0.88 / 0.86 / 0.00; r28: 0.82 / 0.82 / 0.00 |
