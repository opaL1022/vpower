TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 146 ms, 8187: 147 ms, 8188: 147 ms, 8189: 147 ms, 8190: 147 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | >=3.5 | 3.03 |
| mixed4096+EAGLE3 | >=4.25 | 3.70 |
| pd_prio_go | 3.46 | 2.25 |
| pd_prio_go+EAGLE3 | 3.86 | 2.06 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.79 | 1.10 |
| mixed4096+EAGLE3 | 2.05 | 1.28 |
| pd_prio_go | 1.82 | 1.12 |
| pd_prio_go+EAGLE3 | 2.18 | 1.56 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.97 | 1.38 |
| mixed4096+EAGLE3 | 2.24 | 1.80 |
| pd_prio_go | 2.06 | 1.78 |
| pd_prio_go+EAGLE3 | 2.59 | 1.83 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.58 | 1.83 |
| mixed4096+EAGLE3 | 2.59 | 1.83 |
| pd_prio_go | 3.04 | 1.92 |
| pd_prio_go+EAGLE3 | 3.61 | 1.94 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 0.55 | 0.51 |
| mixed4096+EAGLE3 | 1.07 | 1.01 |
| pd_prio_go | 1.88 | 1.76 |
| pd_prio_go+EAGLE3 | 1.07 | 1.01 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.38 | <0.5 |
| mixed4096+EAGLE3 | 2.62 | <0.5 |
| pd_prio_go | 0.75 | <0.5 |
| pd_prio_go+EAGLE3 | 1.38 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.25 | 0.75 |
| mixed4096+EAGLE3 | 2.62 | 0.75 |
| pd_prio_go | 1.38 | <0.5 |
| pd_prio_go+EAGLE3 | 2.75 | 0.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | 0.75 |
| mixed4096+EAGLE3 | 3.62 | 1.38 |
| pd_prio_go | 2.38 | 2.38 |
| pd_prio_go+EAGLE3 | 3.92 | 1.38 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | 0.75 |
| mixed4096+EAGLE3 | 3.62 | 1.38 |
| pd_prio_go | >=3.75 | 3.12 |
| pd_prio_go+EAGLE3 | >=4.8 | 3.92 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.98 / 0.00; r2.75: 1.00 / 0.61 / 0.00; r3: 1.00 / 0.31 / 0.00; r3.25: 0.92 / 0.33 / 0.00; r3.5: 0.91 / 0.21 / 0.00 |
| mixed4096+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 1.00 / 0.64 / 0.00; r3.75: 0.99 / 0.44 / 0.00; r4: 0.91 / 0.49 / 0.00; r4.25: 0.94 / 0.40 / 0.00 |
| pd_prio_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 1.00; r3: 0.97 / 0.59 / 0.00; r3.25: 0.97 / 0.30 / 0.00; r3.5: 0.89 / 0.33 / 0.00; r3.75: 0.91 / 0.24 / 0.00 |
| pd_prio_go+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3.75: 0.94 / 0.76 / 0.00; r4.1: 0.82 / 0.55 / 0.00; r4.45: 0.69 / 0.49 / 0.00; r4.8: 0.53 / 0.35 / 0.00 |
