TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 146 ms, 8187: 147 ms, 8188: 146 ms, 8189: 146 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 3.25 | 3.03 |
| pd_prio_go | 3.57 | 2.17 |
| native_pd_mps50 | 1.78 | 0.62 |
| native_pd_timeslice | 1.79 | 0.65 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.80 | 1.10 |
| pd_prio_go | 1.83 | 1.12 |
| native_pd_mps50 | 1.14 | 0.57 |
| native_pd_timeslice | 1.21 | 0.59 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.91 | 1.23 |
| pd_prio_go | 2.05 | 1.78 |
| native_pd_mps50 | 1.78 | 0.62 |
| native_pd_timeslice | 1.76 | 0.65 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.22 | 1.80 |
| pd_prio_go | 2.92 | 1.87 |
| native_pd_mps50 | 1.79 | 0.69 |
| native_pd_timeslice | 1.81 | 0.75 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 0.55 | 0.51 |
| pd_prio_go | 1.88 | 1.76 |
| native_pd_mps50 | 1.76 | 0.62 |
| native_pd_timeslice | 1.28 | 0.65 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.38 | <0.5 |
| pd_prio_go | 0.75 | <0.5 |
| native_pd_mps50 | 0.75 | <0.5 |
| native_pd_timeslice | 0.75 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.38 | 0.75 |
| pd_prio_go | 1.38 | <0.5 |
| native_pd_mps50 | 2.00 | 1.12 |
| native_pd_timeslice | 1.50 | 0.75 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.38 | 0.75 |
| pd_prio_go | 2.38 | 2.38 |
| native_pd_mps50 | 2.62 | 2.00 |
| native_pd_timeslice | 2.62 | 1.50 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.38 | 0.75 |
| pd_prio_go | 3.75 | 3.25 |
| native_pd_mps50 | 2.62 | 2.62 |
| native_pd_timeslice | >=3 | >=3 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r3: 1.00 / 0.45 / 0.00; r3.5: 0.80 / 0.24 / 0.00; r4: 0.58 / 0.01 / 0.00 |
| pd_prio_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 1.00; r3: 0.97 / 0.58 / 0.00; r3.5: 0.94 / 0.29 / 0.00; r4: 0.67 / 0.04 / 0.00 |
| native_pd_mps50 | r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.25: 0.99 / 0.99 / 0.99; r1.75: 0.92 / 0.93 / 0.92; r2.25: 0.53 / 0.49 / 0.00; r3: 0.13 / 0.10 / 0.00 |
| native_pd_timeslice | r0.5: 1.00 / 1.00 / 1.00; r1: 0.97 / 0.97 / 0.97; r1.25: 0.97 / 0.98 / 0.97; r1.75: 0.91 / 0.91 / 0.00; r2.25: 0.72 / 0.60 / 0.00; r3: 0.47 / 0.14 / 0.00 |
