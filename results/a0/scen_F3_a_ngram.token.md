TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.60 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | 14.27 | 14.03 |
| chunk4096+ngram | 15.17 | 13.05 |
| pd_prio_go | 13.00 | <11 |
| pd_prio_go+ngram | 12.04 | 9.39 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+ngram | <9 | <9 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+ngram | 9.53 | <9 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | 12.00 | <12 |
| pd_prio_go | 12.51 | 11.21 |
| pd_prio_go+ngram | 12.02 | 10.00 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+ngram | <9 | <9 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+ngram | <9 | <9 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | <11 | <11 |
| pd_prio_go+ngram | <9 | <9 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | <12 | <12 |
| pd_prio_go | 11.50 | <11 |
| pd_prio_go+ngram | 12.00 | <9 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | 15.00 | <12 |
| pd_prio_go | >=15 | >=15 |
| pd_prio_go+ngram | >=17 | >=17 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| chunk4096 | r14: 1.00 / 0.01 / 0.00; r15: 0.63 / 0.00 / 0.00; r16: 0.43 / 0.00 / 0.00; r17: 0.27 / 0.00 / 0.00; r18: 0.11 / 0.00 / 0.00 |
| chunk4096+ngram | r12: 1.00 / 0.51 / 0.00; r14: 0.98 / 0.15 / 0.00; r16: 0.84 / 0.02 / 0.00; r18: 0.53 / 0.01 / 0.00; r20: 0.11 / 0.00 / 0.00 |
| pd_prio_go | r11: 0.99 / 0.10 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.90 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.76 / 0.01 / 0.00 |
| pd_prio_go+ngram | r9: 1.00 / 0.95 / 0.00; r11: 0.96 / 0.77 / 0.00; r13: 0.84 / 0.56 / 0.00; r15: 0.71 / 0.41 / 0.00; r17: 0.48 / 0.18 / 0.00 |
