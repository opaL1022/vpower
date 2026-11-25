TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.54 ms; TTFT_solo at L = 511: 19 ms, 8187: 150 ms, 8188: 147 ms, 8189: 150 ms, 8190: 149 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 7.66 | <6 |
| mixed4096+EAGLE3 | 7.61 | <6 |
| pd_prio_go | 4.68 | <3 |
| pd_prio_go+EAGLE3_sync | 5.81 | <4 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <6 | <6 |
| mixed4096+EAGLE3 | <6 | <6 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <4 | <4 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <6 | <6 |
| mixed4096+EAGLE3 | <6 | <6 |
| pd_prio_go | 4.19 | <3 |
| pd_prio_go+EAGLE3_sync | 4.57 | <4 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 6.10 | <6 |
| mixed4096+EAGLE3 | 7.76 | <6 |
| pd_prio_go | >=6 | 3.25 |
| pd_prio_go+EAGLE3_sync | 7.93 | <4 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <6 | <6 |
| mixed4096+EAGLE3 | <6 | <6 |
| pd_prio_go | 4.04 | <3 |
| pd_prio_go+EAGLE3_sync | <4 | <4 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <6 | <6 |
| mixed4096+EAGLE3 | <6 | <6 |
| pd_prio_go | <3 | <3 |
| pd_prio_go+EAGLE3_sync | <4 | <4 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <6 | <6 |
| mixed4096+EAGLE3 | 7.50 | <6 |
| pd_prio_go | 4.50 | <3 |
| pd_prio_go+EAGLE3_sync | 4.50 | <4 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 6.50 | <6 |
| mixed4096+EAGLE3 | >=10 | <6 |
| pd_prio_go | >=6 | 4.50 |
| pd_prio_go+EAGLE3_sync | >=8 | <4 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | >=10 | <6 |
| mixed4096+EAGLE3 | >=10 | <6 |
| pd_prio_go | >=6 | >=6 |
| pd_prio_go+EAGLE3_sync | >=8 | 5.50 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r6: 0.93 / 0.51 / 0.00; r7: 0.92 / 0.12 / 0.00; r8: 0.89 / 0.02 / 0.00; r9: 0.91 / 0.03 / 0.00; r10: 0.85 / 0.01 / 0.00 |
| mixed4096+EAGLE3 | r6: 0.92 / 0.88 / 0.00; r7: 0.92 / 0.80 / 0.00; r8: 0.89 / 0.71 / 0.00; r9: 0.91 / 0.66 / 0.00; r10: 0.85 / 0.58 / 0.00 |
| pd_prio_go | r3: 0.94 / 0.96 / 0.94; r4: 0.93 / 0.94 / 0.93; r5: 0.88 / 0.75 / 0.00; r6: 0.88 / 0.75 / 0.00 |
| pd_prio_go+EAGLE3_sync | r4: 0.93 / 0.94 / 0.00; r5: 0.93 / 0.87 / 0.00; r6: 0.89 / 0.77 / 0.00; r7: 0.89 / 0.75 / 0.00; r8: 0.85 / 0.64 / 0.00 |
