TBT mode: token (bench_serving split)
ref: TPOT_solo = T_iter = 3.76 ms; TTFT_solo at L = 8186: 145 ms, 8187: 146 ms, 8188: 147 ms, 8189: 147 ms, 8190: 146 ms, 8191: 146 ms

#### v1 tight
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | >=3.5 | 3.03 |
| pd_prio_go | 3.45 | 2.17 |
| mixed4096+EAGLE3 | >=4.25 | 3.61 |
| pd_prio_go+EAGLE3 | 3.89 | 2.11 |
| native_pd_timeslice | 1.79 | 0.62 |
| native_pd_mps50 | 1.80 | 0.62 |
| native_pd_timeslice+EAGLE3 | 1.79 | 0.65 |
| native_pd_mps50+EAGLE3 | 1.79 | 0.58 |

#### deadline k=2
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.79 | 1.10 |
| pd_prio_go | 1.82 | 1.12 |
| mixed4096+EAGLE3 | 2.03 | 1.28 |
| pd_prio_go+EAGLE3 | 2.22 | 1.56 |
| native_pd_timeslice | 1.17 | 0.59 |
| native_pd_mps50 | 1.15 | 0.57 |
| native_pd_timeslice+EAGLE3 | 1.79 | 0.62 |
| native_pd_mps50+EAGLE3 | 1.79 | 0.59 |

#### deadline k=3
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 1.93 | 1.23 |
| pd_prio_go | 2.04 | 1.78 |
| mixed4096+EAGLE3 | 2.23 | 1.80 |
| pd_prio_go+EAGLE3 | 2.67 | 1.84 |
| native_pd_timeslice | 1.76 | 0.65 |
| native_pd_mps50 | 1.80 | 0.62 |
| native_pd_timeslice+EAGLE3 | 1.81 | 0.69 |
| native_pd_mps50+EAGLE3 | 1.79 | 0.59 |

#### deadline k=5
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 2.64 | 1.84 |
| pd_prio_go | 3.02 | 1.90 |
| mixed4096+EAGLE3 | 2.54 | 1.83 |
| pd_prio_go+EAGLE3 | 3.77 | 1.97 |
| native_pd_timeslice | 1.79 | 0.75 |
| native_pd_mps50 | 1.81 | 0.69 |
| native_pd_timeslice+EAGLE3 | 1.86 | 1.27 |
| native_pd_mps50+EAGLE3 | 1.81 | 0.62 |

#### joint (TTFT tight & p99 TBT<=5*T_iter)
| arm | goodput 90% | goodput 99% |
|--|--:|--:|
| mixed4096 | 0.55 | 0.51 |
| pd_prio_go | 1.07 | 1.01 |
| mixed4096+EAGLE3 | 1.07 | 1.01 |
| pd_prio_go+EAGLE3 | 1.07 | 1.01 |
| native_pd_timeslice | 1.28 | 0.62 |
| native_pd_mps50 | 1.80 | 0.62 |
| native_pd_timeslice+EAGLE3 | 1.76 | 0.65 |
| native_pd_mps50+EAGLE3 | 1.79 | 0.58 |

#### sarathi m=2 (p90 / p99 TBT <= 2*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 1.38 | 0.75 |
| pd_prio_go | 0.75 | <0.5 |
| mixed4096+EAGLE3 | 2.62 | <0.5 |
| pd_prio_go+EAGLE3 | 1.38 | <0.5 |
| native_pd_timeslice | 0.75 | <0.5 |
| native_pd_mps50 | 0.75 | <0.5 |
| native_pd_timeslice+EAGLE3 | 2.00 | <0.5 |
| native_pd_mps50+EAGLE3 | 2.00 | <0.5 |

#### sarathi m=3 (p90 / p99 TBT <= 3*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.25 | 0.75 |
| pd_prio_go | 1.38 | <0.5 |
| mixed4096+EAGLE3 | 2.62 | 1.38 |
| pd_prio_go+EAGLE3 | 2.75 | 0.75 |
| native_pd_timeslice | 1.50 | 0.75 |
| native_pd_mps50 | 2.00 | 1.12 |
| native_pd_timeslice+EAGLE3 | 2.62 | 0.75 |
| native_pd_mps50+EAGLE3 | 2.62 | 2.00 |

#### sarathi m=5 (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | 0.75 |
| pd_prio_go | 2.38 | 1.38 |
| mixed4096+EAGLE3 | 3.62 | 1.38 |
| pd_prio_go+EAGLE3 | 3.92 | 1.38 |
| native_pd_timeslice | 2.62 | 1.50 |
| native_pd_mps50 | 2.62 | 2.62 |
| native_pd_timeslice+EAGLE3 | >=3 | 2.00 |
| native_pd_mps50+EAGLE3 | 2.62 | 2.62 |

#### sarathi m=10 (p90 / p99 TBT <= 10*T_iter, queueing median < 2 s): largest passing rate
| arm | p90 version | p99 version |
|--|--:|--:|
| mixed4096 | 2.88 | 0.75 |
| pd_prio_go | >=3.75 | 3.12 |
| mixed4096+EAGLE3 | 3.62 | 1.38 |
| pd_prio_go+EAGLE3 | >=4.8 | 3.92 |
| native_pd_timeslice | >=3 | >=3 |
| native_pd_mps50 | 2.62 | 2.62 |
| native_pd_timeslice+EAGLE3 | >=3 | >=3 |
| native_pd_mps50+EAGLE3 | 2.62 | 2.62 |

#### attainment per rate (v1 tight / deadline k=3 / joint)
| arm | rate: v1 / dl3 / joint |
|--|--|
| mixed4096 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r2.75: 1.00 / 0.60 / 0.00; r3: 1.00 / 0.30 / 0.00; r3.25: 0.92 / 0.33 / 0.00; r3.5: 0.91 / 0.21 / 0.00 |
| pd_prio_go | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.97 / 0.57 / 0.00; r3.25: 0.96 / 0.30 / 0.00; r3.5: 0.88 / 0.32 / 0.00; r3.75: 0.91 / 0.23 / 0.00 |
| mixed4096+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 1.00 / 0.63 / 0.00; r3.75: 0.98 / 0.42 / 0.00; r4: 0.91 / 0.47 / 0.00; r4.25: 0.93 / 0.37 / 0.00 |
| pd_prio_go+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3.75: 0.94 / 0.78 / 0.00; r4.1: 0.83 / 0.55 / 0.00; r4.45: 0.69 / 0.48 / 0.00; r4.8: 0.54 / 0.35 / 0.00 |
| native_pd_timeslice | r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.97 / 0.96; r1.25: 0.96 / 0.98 / 0.96; r1.75: 0.91 / 0.91 / 0.00; r2.25: 0.72 / 0.60 / 0.00; r3: 0.46 / 0.13 / 0.00 |
| native_pd_mps50 | r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.25: 0.99 / 0.99 / 0.99; r1.75: 0.93 / 0.93 / 0.93; r2.25: 0.68 / 0.67 / 0.68; r3: 0.22 / 0.18 / 0.00 |
| native_pd_timeslice+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 0.97 / 0.97 / 0.97; r1.25: 0.98 / 0.99 / 0.98; r1.75: 0.91 / 0.91 / 0.91; r2.25: 0.75 / 0.80 / 0.00; r3: 0.48 / 0.50 / 0.00 |
| native_pd_mps50+EAGLE3 | r0.5: 1.00 / 1.00 / 1.00; r1: 0.94 / 0.95 / 0.94; r1.25: 0.98 / 0.99 / 0.98; r1.75: 0.92 / 0.92 / 0.92; r2.25: 0.66 / 0.67 / 0.66; r3: 0.18 / 0.18 / 0.18 |
