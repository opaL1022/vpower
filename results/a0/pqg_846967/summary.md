### grids actually launched on the prefill partition (layer 0, profiler)
- split 4 (prefill 100 SM), attn (0, 2048), limit None: grid 132
- split 4 (prefill 100 SM), attn (0, 2048), limit 100: grid 100
- split 4 (prefill 100 SM), gemm 2048, limit None: grid 132
- split 4 (prefill 100 SM), gemm 2048, limit 100: grid 100
- split 6 (prefill 84 SM), attn (0, 2048), limit None: grid 132
- split 6 (prefill 84 SM), attn (0, 2048), limit 84: grid 84
- split 6 (prefill 84 SM), gemm 2048, limit None: grid 132
- split 6 (prefill 84 SM), gemm 2048, limit 84: grid 84
- split 8 (prefill 68 SM), attn (0, 2048), limit None: grid 132
- split 8 (prefill 68 SM), attn (0, 2048), limit 68: grid 68
- split 8 (prefill 68 SM), gemm 2048, limit None: grid 132
- split 8 (prefill 68 SM), gemm 2048, limit 68: grid 68
- split full (prefill 132 SM), attn (0, 2048), limit None: grid 132
- split full (prefill 132 SM), gemm 2048, limit None: grid 132

### prefill-side work alone (48 layers, ms): unlimited grid -> grid limited to the partition
| work | full GPU | prefill 100 SM: unlim → lim | prefill 84 SM: unlim → lim | prefill 68 SM: unlim → lim |
|--|--:|--|--|--|
| attn (0, 2048) | 4.01 | 5.88 → 5.17 (-12%) | 6.35 → 5.91 (-7%) | 7.03 → 6.95 (-1%) |
| gemm 2048 | 4.40 | 7.37 → 2.42 (-67%) | 7.22 → 6.48 (-10%) | 7.20 → 7.22 (+0%) |

### concurrent, layer-synchronous: span and decode attention (ms). D alone on the decode partition in [ ]
| bs | work | full: span / D | gc32: span unlim → lim / D unlim → lim [D alone] | gc48: span unlim → lim / D unlim → lim [D alone] | gc64: span unlim → lim / D unlim → lim [D alone] |
|--:|--|--|--|--|--|
| 64 | attn (0, 2048) | 7.21 / 6.01 | 8.61 → 8.60 / 8.42 → 8.41 [7.57] | 7.03 → 6.80 / 6.48 → 6.55 [5.72] | 7.89 → 7.75 / 5.21 → 5.21 [4.50] |
| 64 | gemm 2048 | 7.52 / 5.41 | 9.27 → 8.62 / 9.08 → 8.42 [7.57] | 8.19 → 7.35 / 6.84 → 6.70 [5.72] | 8.47 → 8.52 / 5.43 → 5.42 [4.50] |

D alone, full GPU: bs=64 3.18
