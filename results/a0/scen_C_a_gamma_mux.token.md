TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.61 ms; TTFT_solo at L = 2045: 37 ms, 2046: 37 ms, 2047: 37 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.60 | <0.5 |
| muxwise_pub | <0.5 | <0.5 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | <0.5 | <0.5 |
| muxwise_pub | <0.5 | <0.5 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | <0.5 | <0.5 |
| muxwise_pub | <0.5 | <0.5 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.25 | 1.12 |
| muxwise_pub | <0.5 | <0.5 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | <0.5 | <0.5 |
| muxwise_pub | <0.5 | <0.5 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | <0.5 | <0.5 |
| muxwise_pub | <0.5 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 3.50 | <0.5 |
| muxwise_pub | 1.50 | <0.5 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | >=4 | <0.5 |
| muxwise_pub | 3.50 | <0.5 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | >=4 | 1.50 |
| muxwise_pub | >=4 | >=4 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 (control) | r0.5: 0.98 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.96 / 0.71 / 0.00; r3: 0.86 / 0.61 / 0.00; r4: 0.78 / 0.43 / 0.00 |
| muxwise_pub | r0.5: 0.80 / 0.76 / 0.00; r1: 0.89 / 0.87 / 0.00; r2: 0.60 / 0.43 / 0.00; r3: 0.51 / 0.37 / 0.00; r4: 0.46 / 0.25 / 0.00 |
