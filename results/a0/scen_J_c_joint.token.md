TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 144 ms, 8187: 146 ms, 8188: 146 ms, 8189: 146 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | >=2.75 | >=2.75 |
| native_pd_mps50 | 1.81 | 0.62 |
| pd_prio_go | >=2.75 | >=2.75 |
| pd_spread40_go | >=2.75 | 2.50 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.79 | 1.10 |
| native_pd_mps50 | 1.23 | 0.57 |
| pd_prio_go | 1.82 | 1.12 |
| pd_spread40_go | 1.81 | 1.12 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.97 | 1.28 |
| native_pd_mps50 | 1.80 | 0.62 |
| pd_prio_go | 2.26 | 1.80 |
| pd_spread40_go | 2.06 | 1.56 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | >=2.75 | 2.55 |
| native_pd_mps50 | 1.81 | 0.69 |
| pd_prio_go | >=2.75 | >=2.75 |
| pd_spread40_go | >=2.75 | 2.46 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 0.55 | 0.51 |
| native_pd_mps50 | 1.81 | 0.62 |
| pd_prio_go | 1.80 | 1.75 |
| pd_spread40_go | 1.07 | 1.01 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.38 | <0.5 |
| native_pd_mps50 | 0.75 | <0.5 |
| pd_prio_go | 0.75 | <0.5 |
| pd_spread40_go | 0.75 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.00 | 0.75 |
| native_pd_mps50 | 2.00 | 1.38 |
| pd_prio_go | 1.38 | <0.5 |
| pd_spread40_go | 2.00 | 0.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2.75 | 0.75 |
| native_pd_mps50 | 2.50 | 2.50 |
| pd_prio_go | 2.50 | 2.00 |
| pd_spread40_go | 2.50 | 1.38 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2.75 | 0.75 |
| native_pd_mps50 | 2.50 | 2.50 |
| pd_prio_go | >=2.75 | >=2.75 |
| pd_spread40_go | >=2.75 | >=2.75 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r2.25: 1.00 / 0.81 / 0.00; r2.75: 1.00 / 0.52 / 0.00 |
| native_pd_mps50 | r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.75: 0.93 / 0.93 / 0.93; r2.25: 0.69 / 0.67 / 0.69; r2.75: 0.31 / 0.30 / 0.00 |
| pd_prio_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 1.00; r2.25: 1.00 / 0.90 / 0.00; r2.75: 0.99 / 0.73 / 0.00 |
| pd_spread40_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 0.99 / 0.00; r2.25: 1.00 / 0.85 / 0.00; r2.75: 0.98 / 0.66 / 0.00 |
