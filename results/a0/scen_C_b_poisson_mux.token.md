TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.51 ms; TTFT_solo at L = 511: 19 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 24.42 | 24.03 |
| muxwise_pub | 7.62 | <2 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.31 | 2.03 |
| muxwise_pub | <2 | <2 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 9.79 | 9.08 |
| muxwise_pub | <2 | <2 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 22.26 | 22.03 |
| muxwise_pub | 5.04 | 2.39 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 14.80 | 14.08 |
| muxwise_pub | <2 | <2 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 3.50 | <2 |
| muxwise_pub | <2 | <2 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 11.50 | <2 |
| muxwise_pub | 3.50 | <2 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 18.00 | 18.00 |
| muxwise_pub | 6.75 | <2 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | >=30 | 25.00 |
| muxwise_pub | 6.75 | <2 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 (control) | r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.37 / 1.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.36 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00 |
| muxwise_pub | r2: 0.98 / 0.79 / 0.00; r5: 0.93 / 0.01 / 0.00; r6: 0.93 / 0.00 / 0.00; r7.5: 0.90 / 0.00 / 0.00; r9: 0.86 / 0.00 / 0.00; r14: 0.19 / 0.00 / 0.00 |
