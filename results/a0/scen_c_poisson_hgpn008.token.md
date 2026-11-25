TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.77 ms; TTFT_solo at L = 8185: 147 ms, 8186: 147 ms, 8187: 146 ms, 8188: 146 ms, 8189: 146 ms, 8190: 147 ms, 8191: 147 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.25 | 3.02 |
| mixed4096+EAGLE3 | 4.04 | 3.57 |
| pd_prio_go | 3.58 | <3 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | 3.08 | <3 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | <3.5 | <3.5 |
| pd_prio_go | <3 | <3 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | <3 | <3 |
| mixed4096+EAGLE3 | 3.75 | <3.5 |
| pd_prio_go | <3 | <3 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 3.25 | <3 |
| mixed4096+EAGLE3 | 3.75 | <3.5 |
| pd_prio_go | 3.75 | 3.25 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r3: 1.00 / 0.47 / 0.00; r3.5: 0.80 / 0.10 / 0.00; r4: 0.45 / 0.02 / 0.00; r4.5: 0.17 / 0.00 / 0.00 |
| mixed4096+EAGLE3 | r3.5: 1.00 / 0.69 / 0.00; r4: 0.93 / 0.30 / 0.00; r4.5: 0.48 / 0.14 / 0.00; r5: 0.12 / 0.02 / 0.00 |
| pd_prio_go | r3: 0.98 / 0.66 / 0.00; r3.5: 0.96 / 0.20 / 0.00; r4: 0.61 / 0.06 / 0.00; r4.5: 0.36 / 0.03 / 0.00 |
