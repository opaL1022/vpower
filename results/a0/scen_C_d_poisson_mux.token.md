TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 149 ms, 8189: 147 ms, 8190: 147 ms, 8191: 148 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 8.14 | 1.00 |
| muxwise_pub | 3.54 | <1 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.39 | 1.18 |
| muxwise_pub | <1 | <1 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 4.35 | 2.50 |
| muxwise_pub | 1.72 | <1 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 5.84 | 4.20 |
| muxwise_pub | 3.56 | 1.43 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.09 | 1.00 |
| muxwise_pub | 1.08 | <1 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 2.50 | <1 |
| muxwise_pub | 1.50 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 5.75 | 2.50 |
| muxwise_pub | 3.50 | <1 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 7.25 | 2.50 |
| muxwise_pub | 4.50 | 1.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | >=9.5 | 3.50 |
| muxwise_pub | >=5 | 2.50 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 (control) | r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.94 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.36 / 0.00; r8: 0.90 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00 |
| muxwise_pub | r1: 0.97 / 0.99 / 0.97; r2: 0.93 / 0.87 / 0.00; r3: 0.92 / 0.58 / 0.00; r4: 0.88 / 0.30 / 0.00; r5: 0.81 / 0.05 / 0.00 |
