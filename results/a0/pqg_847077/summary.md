### grids actually launched on the prefill partition (layer 0, profiler)
- split 4 (prefill 100 SM), attn (0, 512), limit None: grid 132
- split 4 (prefill 100 SM), attn (0, 512), limit 100: grid 100
- split 4 (prefill 100 SM), attn (0, 2048), limit None: grid 132
- split 4 (prefill 100 SM), attn (0, 2048), limit 100: grid 100
- split 4 (prefill 100 SM), attn (4096, 2048), limit None: grid 132
- split 4 (prefill 100 SM), attn (4096, 2048), limit 100: grid 100
- split 4 (prefill 100 SM), gemm 512, limit None: grid 132
- split 4 (prefill 100 SM), gemm 512, limit 100: grid 100
- split 4 (prefill 100 SM), gemm 2048, limit None: grid 132
- split 4 (prefill 100 SM), gemm 2048, limit 100: grid 100
- split 6 (prefill 84 SM), attn (0, 512), limit None: grid 132
- split 6 (prefill 84 SM), attn (0, 512), limit 84: grid 84
- split 6 (prefill 84 SM), attn (0, 2048), limit None: grid 132
- split 6 (prefill 84 SM), attn (0, 2048), limit 84: grid 84
- split 6 (prefill 84 SM), attn (4096, 2048), limit None: grid 132
- split 6 (prefill 84 SM), attn (4096, 2048), limit 84: grid 84
- split 6 (prefill 84 SM), gemm 512, limit None: grid 132
- split 6 (prefill 84 SM), gemm 512, limit 84: grid 84
- split 6 (prefill 84 SM), gemm 2048, limit None: grid 132
- split 6 (prefill 84 SM), gemm 2048, limit 84: grid 84
- split 8 (prefill 68 SM), attn (0, 512), limit None: grid 132
- split 8 (prefill 68 SM), attn (0, 512), limit 68: grid 68
- split 8 (prefill 68 SM), attn (0, 2048), limit None: grid 132
- split 8 (prefill 68 SM), attn (0, 2048), limit 68: grid 68
- split 8 (prefill 68 SM), attn (4096, 2048), limit None: grid 132
- split 8 (prefill 68 SM), attn (4096, 2048), limit 68: grid 68
- split 8 (prefill 68 SM), gemm 512, limit None: grid 132
- split 8 (prefill 68 SM), gemm 512, limit 68: grid 68
- split 8 (prefill 68 SM), gemm 2048, limit None: grid 132
- split 8 (prefill 68 SM), gemm 2048, limit 68: grid 68
- split full (prefill 132 SM), attn (0, 512), limit None: grid 132
- split full (prefill 132 SM), attn (0, 2048), limit None: grid 132
- split full (prefill 132 SM), attn (4096, 2048), limit None: grid 132
- split full (prefill 132 SM), gemm 512, limit None: grid 132
- split full (prefill 132 SM), gemm 2048, limit None: grid 132

### prefill-side work alone (48 layers, ms): unlimited grid -> grid limited to the partition
| work | full GPU | prefill 100 SM: unlim → lim | prefill 84 SM: unlim → lim | prefill 68 SM: unlim → lim |
|--|--:|--|--|--|
| attn (0, 2048) | 4.13 | 5.87 → 5.16 (-12%) | 6.33 → 5.89 (-7%) | 6.86 → 6.92 (+1%) |
| attn (0, 512) | 1.24 | 1.38 → 1.32 (-4%) | 1.45 → 1.36 (-6%) | 1.49 → 1.25 (-16%) |
| attn (4096, 2048) | 13.77 | 19.37 → 19.10 (-1%) | 22.24 → 22.28 (+0%) | 25.37 → 25.27 (-0%) |
| gemm 2048 | 4.47 | 7.33 → 2.40 (-67%) | 7.20 → 6.51 (-10%) | 7.11 → 7.19 (+1%) |
| gemm 512 | 0.94 | 1.39 → 0.99 (-29%) | 1.40 → 1.15 (-17%) | 1.40 → 1.08 (-23%) |

### concurrent, layer-synchronous: span and decode attention (ms). D alone on the decode partition in [ ]
| bs | work | full: span / D | gc32: span unlim → lim / D unlim → lim [D alone] | gc48: span unlim → lim / D unlim → lim [D alone] | gc64: span unlim → lim / D unlim → lim [D alone] |
|--:|--|--|--|--|--|
| 16 | attn (0, 2048) | 5.23 / 3.05 | 6.30 → 5.62 / 3.25 → 3.26 [2.81] | 6.77 → 6.33 / 2.68 → 2.68 [2.25] | 7.52 → 7.40 / 2.38 → 2.26 [1.79] |
| 16 | attn (0, 512) | 2.28 / 1.81 | 3.31 → 3.32 / 3.07 → 3.08 [2.81] | 2.77 → 2.69 / 2.51 → 2.50 [2.25] | 2.30 → 2.29 / 2.06 → 2.04 [1.79] |
| 16 | attn (4096, 2048) | 14.75 / 7.52 | 19.84 → 19.51 / 3.26 → 3.25 [2.81] | 22.70 → 22.72 / 2.66 → 2.67 [2.25] | 25.99 → 25.92 / 2.21 → 2.32 [1.79] |
| 16 | gemm 2048 | 5.63 / 3.42 | 7.88 → 3.52 / 3.65 → 3.35 [2.81] | 7.76 → 6.93 / 2.83 → 2.82 [2.25] | 7.76 → 7.75 / 2.42 → 2.43 [1.79] |
| 16 | gemm 512 | 2.19 / 1.87 | 3.20 → 3.22 / 3.01 → 3.03 [2.81] | 2.67 → 2.68 / 2.44 → 2.46 [2.25] | 2.21 → 2.19 / 1.98 → 2.00 [1.79] |
| 64 | attn (0, 2048) | 7.08 / 5.72 | 8.61 → 8.56 / 8.38 → 8.37 [7.62] | 6.98 → 6.74 / 6.46 → 6.49 [5.74] | 7.72 → 7.61 / 5.18 → 5.15 [4.49] |
| 64 | attn (0, 512) | 4.18 / 3.83 | 8.11 → 8.12 / 7.92 → 7.92 [7.62] | 6.25 → 6.25 / 6.04 → 6.06 [5.74] | 5.14 → 5.06 / 4.98 → 4.82 [4.49] |
| 64 | attn (4096, 2048) | 16.51 / 9.53 | 20.05 → 19.79 / 8.56 → 8.55 [7.62] | 22.97 → 23.00 / 6.56 → 6.58 [5.74] | 26.33 → 26.18 / 5.18 → 5.10 [4.49] |
| 64 | gemm 2048 | 7.51 / 5.32 | 9.24 → 8.56 / 9.06 → 8.38 [7.62] | 8.12 → 7.29 / 6.78 → 6.68 [5.74] | 8.48 → 8.45 / 5.49 → 5.39 [4.49] |
| 64 | gemm 512 | 3.98 / 3.62 | 8.03 → 8.05 / 7.80 → 7.86 [7.62] | 6.23 → 6.19 / 5.99 → 5.97 [5.74] | 5.09 → 4.88 / 4.89 → 4.70 [4.49] |
| 128 | attn (0, 2048) | 9.62 / 8.57 | 15.14 → 15.24 / 14.94 → 15.00 [14.18] | 10.87 → 10.91 / 10.68 → 10.69 [9.90] | 9.07 → 9.13 / 8.87 → 8.98 [8.02] |
| 128 | attn (0, 512) | 6.50 / 5.97 | 14.68 → 14.74 / 14.49 → 14.48 [14.18] | 10.48 → 10.41 / 10.23 → 10.20 [9.90] | 8.67 → 8.64 / 8.53 → 8.39 [8.02] |
| 128 | attn (4096, 2048) | 18.89 / 12.90 | 20.26 → 19.95 / 15.42 → 15.37 [14.18] | 23.13 → 23.17 / 10.90 → 10.94 [9.90] | 26.53 → 26.47 / 8.96 → 8.97 [8.02] |
| 128 | gemm 2048 | 9.81 / 7.99 | 15.96 → 15.18 / 15.71 → 14.98 [14.18] | 11.30 → 11.23 / 11.11 → 11.03 [9.90] | 9.54 → 9.58 / 9.30 → 9.33 [8.02] |
| 128 | gemm 512 | 6.39 / 6.05 | 14.59 → 14.63 / 14.41 → 14.45 [14.18] | 10.39 → 10.41 / 10.16 → 10.16 [9.90] | 8.51 → 8.49 / 8.26 → 8.24 [8.02] |

D alone, full GPU: bs=16 1.39, bs=64 3.18, bs=128 5.61
