TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.78 ms; TTFT_solo at L = 8186: 144 ms, 8187: 146 ms, 8188: 145 ms, 8189: 145 ms, 8190: 145 ms, 8191: 145 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | >=3.5 | 3.03 |
| muxwise_pub | 2.56 | 2.28 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 1.79 | 1.10 |
| muxwise_pub | 1.40 | 1.04 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 1.97 | 1.38 |
| muxwise_pub | 1.82 | 1.14 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 2.77 | 1.86 |
| muxwise_pub | 2.08 | 1.78 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 (control) | 0.55 | 0.51 |
| muxwise_pub | 0.55 | 0.51 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 1.38 | <0.5 |
| muxwise_pub | 0.75 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 2.25 | 0.75 |
| muxwise_pub | 1.38 | <0.5 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 2.88 | 0.75 |
| muxwise_pub | 2.00 | 0.75 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 (control) | 2.88 | 0.75 |
| muxwise_pub | 2.50 | 2.00 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 (control) | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.98 / 0.00; r2.75: 1.00 / 0.61 / 0.00; r3: 1.00 / 0.32 / 0.00; r3.25: 0.93 / 0.35 / 0.00; r3.5: 0.93 / 0.21 / 0.00 |
| muxwise_pub | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.95 / 0.00; r2.25: 1.00 / 0.63 / 0.00; r2.75: 0.84 / 0.28 / 0.00; r3.25: 0.59 / 0.02 / 0.00 |
