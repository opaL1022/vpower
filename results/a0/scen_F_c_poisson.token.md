TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 144 ms, 8187: 144 ms, 8188: 146 ms, 8189: 146 ms, 8190: 145 ms, 8191: 145 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.34 | 1.91 |
| mixed4096+EAGLE3 | 4.07 | 2.57 |
| pd_prio_go | 3.57 | 2.75 |
| pd_prio_go+EAGLE3 | 4.04 | 2.75 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.80 | 1.10 |
| mixed4096+EAGLE3 | 2.00 | 1.28 |
| pd_prio_go | 1.82 | 1.12 |
| pd_prio_go+EAGLE3 | 2.12 | 1.56 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.89 | 1.23 |
| mixed4096+EAGLE3 | 2.15 | 1.76 |
| pd_prio_go | 2.06 | 1.78 |
| pd_prio_go+EAGLE3 | 2.46 | 1.82 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.14 | 1.79 |
| mixed4096+EAGLE3 | 2.36 | 1.81 |
| pd_prio_go | 3.05 | 1.94 |
| pd_prio_go+EAGLE3 | 3.61 | 2.00 |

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
| mixed4096+EAGLE3 | 2.88 | <0.5 |
| pd_prio_go | 0.75 | <0.5 |
| pd_prio_go+EAGLE3 | 1.38 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.62 | 0.75 |
| mixed4096+EAGLE3 | 2.88 | 1.38 |
| pd_prio_go | 1.38 | <0.5 |
| pd_prio_go+EAGLE3 | 2.62 | 0.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.62 | 0.75 |
| mixed4096+EAGLE3 | 2.88 | 1.38 |
| pd_prio_go | 2.38 | 2.38 |
| pd_prio_go+EAGLE3 | 2.62 | 1.38 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.62 | 0.75 |
| mixed4096+EAGLE3 | 2.88 | 1.38 |
| pd_prio_go | 3.75 | 3.25 |
| pd_prio_go+EAGLE3 | >=5 | 3.75 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r3.5: 0.89 / 0.13 / 0.00; r4: 0.35 / 0.06 / 0.00; r4.5: 0.17 / 0.02 / 0.00; r5: 0.05 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 0.99 / 0.00; r4: 0.97 / 0.47 / 0.00; r4.5: 0.44 / 0.14 / 0.00; r5: 0.46 / 0.05 / 0.00; r5.5: 0.06 / 0.00 / 0.00 |
| pd_prio_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 1.00; r3: 0.99 / 0.60 / 0.00; r3.5: 0.93 / 0.23 / 0.00; r4: 0.72 / 0.10 / 0.00; r4.5: 0.49 / 0.01 / 0.00 |
| pd_prio_go+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 0.98 / 0.76 / 0.00; r4: 0.92 / 0.55 / 0.00; r4.5: 0.67 / 0.39 / 0.00; r5: 0.37 / 0.16 / 0.00 |
