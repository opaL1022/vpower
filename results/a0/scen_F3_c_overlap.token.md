TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 154 ms, 8187: 146 ms, 8188: 148 ms, 8189: 147 ms, 8190: 147 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.33 | 3.04 |
| pd_prio_g | 3.45 | 3.06 |
| pd_prio_go | 3.49 | <3 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | 3.07 | <3 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| pd_prio_g | <3 | <3 |
| pd_prio_go | <3 | <3 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.12 | <3 |
| pd_prio_g | 3.62 | 3.12 |
| pd_prio_go | >=3.75 | 3.12 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r3: 1.00 / 0.53 / 0.00; r3.25: 0.94 / 0.26 / 0.00; r3.5: 0.82 / 0.17 / 0.00; r3.75: 0.68 / 0.07 / 0.00 |
| pd_prio_g | r3: 0.99 / 0.53 / 0.00; r3.25: 0.98 / 0.25 / 0.00; r3.5: 0.88 / 0.18 / 0.00; r3.75: 0.86 / 0.08 / 0.00 |
| pd_prio_go | r3: 0.99 / 0.65 / 0.00; r3.25: 0.98 / 0.33 / 0.00; r3.5: 0.90 / 0.30 / 0.00; r3.75: 0.91 / 0.18 / 0.00 |
