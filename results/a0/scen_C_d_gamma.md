TBT mode: step (merged deliveries)
ref: TPOT_solo = T_iter = 3.53 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 145 ms, 8189: 145 ms, 8190: 145 ms, 8191: 144 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <0.25 | <0.25 |
| mixed4096+EAGLE3 | <0.25 | <0.25 |
| pd_prio_go | <0.25 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.50 | <0.25 |
| mixed4096+EAGLE3 | 0.38 | <0.25 |
| pd_prio_go | 0.75 | <0.25 |
| pd_prio_go+EAGLE3 | 0.38 | <0.25 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2 | <0.25 |
| mixed4096+EAGLE3 | >=2 | <0.25 |
| pd_prio_go | >=2 | 1.50 |
| pd_prio_go+EAGLE3 | >=2 | <0.25 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2 | 0.75 |
| mixed4096+EAGLE3 | >=2 | <0.25 |
| pd_prio_go | >=2 | >=2 |
| pd_prio_go+EAGLE3 | >=2 | >=2 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.25: 0.81 / 0.84 / 0.00; r0.5: 0.81 / 0.80 / 0.00; r1: 0.71 / 0.58 / 0.00; r2: 0.70 / 0.41 / 0.00 |
| mixed4096+EAGLE3 | r0.25: 0.81 / 0.83 / 0.00; r0.5: 0.80 / 0.79 / 0.00; r1: 0.71 / 0.66 / 0.00; r2: 0.70 / 0.54 / 0.00 |
| pd_prio_go | r0.25: 0.78 / 0.85 / 0.78; r0.5: 0.78 / 0.79 / 0.78; r1: 0.68 / 0.58 / 0.68; r2: 0.57 / 0.49 / 0.00 |
| pd_prio_go+EAGLE3 | r0.25: 0.78 / 0.82 / 0.00; r0.5: 0.74 / 0.79 / 0.00; r1: 0.66 / 0.67 / 0.00; r2: 0.53 / 0.54 / 0.00 |
