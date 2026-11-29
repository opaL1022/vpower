TBT mode: step (merged deliveries)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 146 ms, 8188: 146 ms, 8189: 147 ms, 8190: 149 ms, 8191: 145 ms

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
| pd_prio_go | 1.21 | 0.57 |
| pd_prio_go+EAGLE3 | 1.25 | <0.25 |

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
| mixed4096 | 0.75 | <0.25 |
| mixed4096+EAGLE3 | 0.75 | <0.25 |
| pd_prio_go | 0.75 | <0.25 |
| pd_prio_go+EAGLE3 | <0.25 | <0.25 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2 | <0.25 |
| mixed4096+EAGLE3 | >=2 | <0.25 |
| pd_prio_go | >=2 | 0.75 |
| pd_prio_go+EAGLE3 | 1.50 | <0.25 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=2 | 0.75 |
| mixed4096+EAGLE3 | >=2 | <0.25 |
| pd_prio_go | >=2 | >=2 |
| pd_prio_go+EAGLE3 | >=2 | 1.50 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.25: 0.77 / 0.78 / 0.00; r0.5: 0.75 / 0.86 / 0.75; r1: 0.67 / 0.58 / 0.00; r2: 0.59 / 0.38 / 0.00 |
| mixed4096+EAGLE3 | r0.25: 0.77 / 0.78 / 0.00; r0.5: 0.75 / 0.85 / 0.00; r1: 0.66 / 0.63 / 0.00; r2: 0.58 / 0.41 / 0.00 |
| pd_prio_go | r0.25: 0.88 / 0.84 / 0.88; r0.5: 0.88 / 0.95 / 0.88; r1: 0.91 / 0.69 / 0.00; r2: 0.68 / 0.39 / 0.00 |
| pd_prio_go+EAGLE3 | r0.25: 0.88 / 0.85 / 0.00; r0.5: 0.86 / 0.88 / 0.00; r1: 0.86 / 0.76 / 0.00; r2: 0.68 / 0.54 / 0.00 |
