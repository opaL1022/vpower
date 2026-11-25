TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 146 ms, 8187: 147 ms, 8188: 147 ms, 8189: 147 ms, 8190: 147 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| pd_prio_g | 3.45 | 3.05 |
| pd_prio_go | 3.40 | <3 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | 3.05 | <3 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| pd_prio_g | 3.62 | 3.12 |
| pd_prio_go | >=3.75 | 3.12 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| pd_prio_g | r3: 0.99 / 0.52 / 0.00; r3.25: 0.97 / 0.24 / 0.00; r3.5: 0.88 / 0.17 / 0.00; r3.75: 0.84 / 0.08 / 0.00 |
| pd_prio_go | r3: 0.97 / 0.63 / 0.00; r3.25: 0.97 / 0.31 / 0.00; r3.5: 0.86 / 0.28 / 0.00; r3.75: 0.89 / 0.16 / 0.00 |
