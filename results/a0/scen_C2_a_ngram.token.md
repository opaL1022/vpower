TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | 14.22 | 14.02 |
| chunk4096+ngram | 15.21 | 13.54 |
| pd_prio_go | 12.31 | <11 |
| pd_prio_go+ngram | 11.56 | 9.15 |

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
| pd_prio_go+ngram | 9.51 | <9 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <14 | <14 |
| chunk4096+ngram | 12.04 | <12 |
| pd_prio_go | 12.29 | <11 |
| pd_prio_go+ngram | 11.83 | 9.88 |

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
| chunk4096 | r14: 1.00 / 0.01 / 0.00; r15: 0.55 / 0.00 / 0.00; r16: 0.42 / 0.00 / 0.00; r17: 0.26 / 0.00 / 0.00; r18: 0.11 / 0.00 / 0.00 |
| chunk4096+ngram | r12: 1.00 / 0.51 / 0.00; r14: 0.99 / 0.16 / 0.00; r16: 0.84 / 0.03 / 0.00; r18: 0.51 / 0.01 / 0.00; r20: 0.12 / 0.00 / 0.00 |
| pd_prio_go | r11: 0.97 / 0.09 / 0.00; r12: 0.93 / 0.03 / 0.00; r13: 0.83 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.66 / 0.01 / 0.00 |
| pd_prio_go+ngram | r9: 0.99 / 0.94 / 0.00; r11: 0.95 / 0.80 / 0.00; r13: 0.77 / 0.55 / 0.00; r15: 0.65 / 0.39 / 0.00; r17: 0.37 / 0.14 / 0.00 |
