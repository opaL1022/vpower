TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.74 ms; TTFT_solo at L = 8186: 144 ms, 8187: 144 ms, 8188: 146 ms, 8189: 145 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | 3.07 | 2.79 |
| chunk4096+ngram | 4.12 | 3.28 |
| pd_prio_go | 3.40 | <3 |
| pd_prio_go+ngram | 4.03 | 3.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | <2.5 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | 3.09 | <2.5 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | 2.85 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | 3.31 | 2.67 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | 3.17 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | 4.02 | 3.00 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | <2.5 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | <2.5 | <2.5 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | <2.5 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | <2.5 | <2.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | <2.75 | <2.75 |
| chunk4096+ngram | 2.75 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | 2.75 | <2.5 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | >=3.5 | <2.75 |
| chunk4096+ngram | 4.25 | <2.5 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+ngram | 3.75 | <2.5 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| chunk4096 | >=3.5 | <2.75 |
| chunk4096+ngram | >=4.5 | <2.5 |
| pd_prio_go | >=3.75 | 3.12 |
| pd_prio_go+ngram | >=4.5 | >=4.5 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| chunk4096 | r2.75: 1.00 / 0.58 / 0.00; r3: 0.94 / 0.28 / 0.00; r3.25: 0.80 / 0.23 / 0.00; r3.5: 0.65 / 0.11 / 0.00 |
| chunk4096+ngram | r2.5: 1.00 / 0.95 / 0.00; r3: 1.00 / 0.88 / 0.00; r3.5: 0.98 / 0.67 / 0.00; r4: 0.98 / 0.48 / 0.00; r4.5: 0.65 / 0.24 / 0.00 |
| pd_prio_go | r3: 0.98 / 0.60 / 0.00; r3.25: 0.97 / 0.29 / 0.00; r3.5: 0.86 / 0.25 / 0.00; r3.75: 0.88 / 0.14 / 0.00 |
| pd_prio_go+ngram | r2.5: 1.00 / 1.00 / 0.00; r3: 0.99 / 0.98 / 0.00; r3.5: 0.92 / 0.85 / 0.00; r4: 0.92 / 0.84 / 0.00; r4.5: 0.48 / 0.41 / 0.00 |
