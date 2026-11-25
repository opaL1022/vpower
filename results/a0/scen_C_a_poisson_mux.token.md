TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.60 ms; TTFT_solo at L = 2045: 36 ms, 2046: 36 ms, 2047: 36 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 15.51 | 15.05 |
| muxwise_pub | 10.31 | 9.00 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 3.01 | 2.55 |
| muxwise_pub | 1.38 | <1 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 7.05 | 5.20 |
| muxwise_pub | 2.79 | 2.13 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 10.37 | 8.24 |
| muxwise_pub | 5.60 | 5.06 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 1.15 | 1.02 |
| muxwise_pub | <1 | <1 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 3.75 | <1 |
| muxwise_pub | 1.75 | <1 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 11.00 | 1.75 |
| muxwise_pub | 3.75 | <1 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 11.00 | 1.75 |
| muxwise_pub | 3.75 | <1 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 14.50 | 11.00 |
| muxwise_pub | 9.00 | 1.75 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 (control) | r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.85 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.68 / 0.00 / 0.00; r18: 0.35 / 0.00 / 0.00 |
| muxwise_pub | r1: 1.00 / 1.00 / 0.00; r2.5: 1.00 / 0.99 / 0.00; r5: 1.00 / 0.24 / 0.00; r8: 1.00 / 0.01 / 0.00; r10: 0.98 / 0.00 / 0.00; r12: 0.46 / 0.00 / 0.00 |
