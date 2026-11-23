
### M1 turning points (step = whole step; lin = linear-layer increment / step(0))
| bs | graph DECODE ms | eager n=0 ms | +5% (step) | +10% (step) | +5% (lin) | +10% (lin) | free prefill tok/s @5% lin | @10% lin |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 5.06 | 6.17 | 32 | 32 | 32 | 32 | 5181 | 5181 |
| 64 | 7.74 | 9.02 | 0 | 0 | 0 | 0 | 0 | 0 |
| 128 | 13.81 | 15.05 | 64 | 64 | 128 | 256 | 8967 | 15928 |

| bs | n | step ms | Δstep | linear ms | Δlin/step(0) | attn ms | MoE/FFN ms | µs per prefill token | vs graph DECODE |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 0 | 6.17 [6.17-6.18] | +0.0% | 3.09 | +0.0% | 1.62 | 2.03 | 0.0 | +22% |
| 16 | 16 | 6.25 [6.25-6.27] | +1.3% | 3.11 | +0.4% | 1.66 | 2.03 | 5.0 | +24% |
| 16 | 32 | 6.36 [6.35-6.42] | +3.1% | 3.09 | +0.0% | 1.78 | 2.02 | 6.0 | +26% |
| 16 | 64 | 8.92 [8.90-8.98] | +44.5% | 5.54 | +39.8% | 1.85 | 4.33 | 42.9 | +76% |
| 16 | 128 | 8.10 [8.09-8.12] | +31.2% | 4.47 | +22.4% | 2.05 | 2.96 | 15.0 | +60% |
| 16 | 256 | 11.45 [11.41-11.49] | +85.5% | 7.36 | +69.2% | 2.40 | 5.22 | 20.6 | +126% |
| 16 | 512 | 13.78 [13.78-13.81] | +123.3% | 9.77 | +108.2% | 2.19 | 7.20 | 14.9 | +172% |
| 16 | 1024 | 20.53 [20.48-20.58] | +232.4% | 15.49 | +200.9% | 2.87 | 11.65 | 14.0 | +306% |
| 16 | 2048 | 34.74 [34.70-34.76] | +462.7% | 26.85 | +384.9% | 4.91 | 20.17 | 13.9 | +586% |
| 64 | 0 | 9.02 [9.01-9.04] | +0.0% | 3.09 | +0.0% | 4.39 | 2.02 | 0.0 | +16% |
| 64 | 16 | 11.61 [11.59-11.65] | +28.7% | 5.53 | +27.0% | 4.52 | 4.34 | 162.0 | +50% |
| 64 | 32 | 11.95 [11.93-11.97] | +32.5% | 5.40 | +25.6% | 4.98 | 4.22 | 91.7 | +54% |
| 64 | 64 | 12.20 [12.19-12.21] | +35.2% | 5.39 | +25.5% | 5.20 | 4.21 | 49.6 | +58% |
| 64 | 128 | 11.78 [11.76-11.80] | +30.7% | 4.45 | +15.1% | 5.68 | 2.91 | 21.6 | +52% |
| 64 | 256 | 15.44 [15.36-15.46] | +71.2% | 7.10 | +44.4% | 6.58 | 4.98 | 25.1 | +99% |
| 64 | 512 | 16.61 [16.57-16.65] | +84.2% | 9.61 | +72.3% | 5.08 | 7.07 | 14.8 | +115% |
| 64 | 1024 | 23.38 [23.36-23.41] | +159.3% | 15.32 | +135.5% | 5.78 | 11.48 | 14.0 | +202% |
| 64 | 2048 | 37.74 [37.71-37.79] | +318.5% | 26.83 | +263.2% | 7.85 | 20.18 | 14.0 | +387% |
| 128 | 0 | 15.05 [15.02-15.10] | +0.0% | 5.39 | +0.0% | 8.03 | 4.20 | 0.0 | +9% |
| 128 | 16 | 14.40 [14.38-14.42] | -4.3% | 4.44 | -6.3% | 8.30 | 2.96 | -40.5 | +4% |
| 128 | 32 | 15.20 [15.18-15.22] | +1.0% | 4.43 | -6.4% | 9.10 | 2.93 | 4.6 | +10% |
| 128 | 64 | 15.66 [15.63-15.68] | +4.1% | 4.46 | -6.2% | 9.51 | 2.92 | 9.6 | +13% |
| 128 | 128 | 16.72 [16.71-16.73] | +11.1% | 4.62 | -5.1% | 10.37 | 3.20 | 13.0 | +21% |
| 128 | 256 | 20.28 [20.27-20.32] | +34.8% | 6.42 | +6.8% | 12.06 | 4.45 | 20.4 | +47% |
| 128 | 512 | 20.50 [20.47-20.53] | +36.2% | 9.67 | +28.4% | 8.85 | 7.15 | 10.6 | +48% |
| 128 | 1024 | 27.29 [27.28-27.32] | +81.3% | 15.41 | +66.6% | 9.50 | 11.59 | 12.0 | +98% |
| 128 | 2048 | 41.80 [41.79-41.82] | +177.8% | 26.96 | +143.3% | 11.70 | 20.27 | 13.1 | +203% |

### attention: fused (mixed-batch FA3 extend) vs split (decode via DECODE path + prefill via prefill-only extend), 48/36 layers, ms (median [min-max]); invalid 0
| bs | n | D alone | fused | fused − D | split | split − D | fused − split |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 0 | 1.40 | 1.47 [1.47-1.48] | +0.08 | — | +0.00 | +0.00 |
| 16 | 16 | 1.40 | 1.51 [1.50-1.51] | +0.11 | 1.86 [1.85-1.87] | +0.46 | -0.36 |
| 16 | 32 | 1.41 | 1.63 [1.63-1.64] | +0.23 | 1.92 [1.92-1.93] | +0.52 | -0.29 |
| 16 | 64 | 1.39 | 1.69 [1.69-1.70] | +0.31 | 1.94 [1.94-1.94] | +0.55 | -0.24 |
| 16 | 128 | 1.40 | 1.87 [1.86-1.88] | +0.48 | 1.98 [1.97-1.98] | +0.58 | -0.11 |
| 16 | 256 | 1.39 | 2.18 [2.18-2.18] | +0.79 | 2.05 [2.05-2.06] | +0.66 | +0.13 |
| 16 | 512 | 1.40 | 1.90 [1.90-1.90] | +0.50 | 2.24 [2.23-2.24] | +0.84 | -0.34 |
| 16 | 1024 | 1.40 | 2.42 [2.42-2.43] | +1.02 | 2.74 [2.74-2.75] | +1.34 | -0.32 |
| 16 | 2048 | 1.41 | 4.20 [4.20-4.21] | +2.80 | 4.54 [4.53-4.54] | +3.13 | -0.33 |
| 64 | 0 | 4.13 | 4.24 [4.24-4.25] | +0.11 | — | +0.00 | +0.00 |
| 64 | 16 | 4.14 | 4.35 [4.35-4.35] | +0.21 | 4.63 [4.62-4.64] | +0.50 | -0.29 |
| 64 | 32 | 4.12 | 4.87 [4.87-4.88] | +0.75 | 4.67 [4.67-4.68] | +0.55 | +0.20 |
| 64 | 64 | 4.13 | 5.10 [5.09-5.10] | +0.96 | 4.71 [4.70-4.71] | +0.57 | +0.39 |
| 64 | 128 | 4.12 | 5.54 [5.53-5.55] | +1.42 | 4.71 [4.70-4.72] | +0.59 | +0.83 |
| 64 | 256 | 4.12 | 6.39 [6.39-6.40] | +2.27 | 4.81 [4.80-4.81] | +0.68 | +1.59 |
| 64 | 512 | 4.12 | 4.82 [4.82-4.83] | +0.70 | 4.98 [4.98-4.99] | +0.86 | -0.16 |
| 64 | 1024 | 4.13 | 5.42 [5.42-5.43] | +1.29 | 5.50 [5.50-5.51] | +1.37 | -0.08 |
| 64 | 2048 | 4.14 | 7.12 [7.12-7.13] | +2.99 | 7.27 [7.26-7.28] | +3.13 | -0.15 |
| 128 | 0 | 7.70 | 7.81 [7.80-7.81] | +0.11 | — | +0.00 | +0.00 |
| 128 | 16 | 7.71 | 8.07 [8.06-8.07] | +0.35 | 8.21 [8.20-8.22] | +0.50 | -0.14 |
| 128 | 32 | 7.70 | 9.05 [9.05-9.06] | +1.36 | 8.24 [8.23-8.25] | +0.55 | +0.81 |
| 128 | 64 | 7.69 | 9.47 [9.46-9.47] | +1.78 | 8.26 [8.25-8.27] | +0.57 | +1.21 |
| 128 | 128 | 7.71 | 10.31 [10.31-10.32] | +2.60 | 8.31 [8.28-8.33] | +0.59 | +2.01 |
| 128 | 256 | 7.70 | 11.98 [11.97-11.99] | +4.28 | 8.38 [8.36-8.39] | +0.69 | +3.60 |
| 128 | 512 | 7.69 | 8.66 [8.66-8.67] | +0.98 | 8.52 [8.52-8.54] | +0.84 | +0.14 |
| 128 | 1024 | 7.68 | 9.23 [9.22-9.23] | +1.54 | 9.04 [9.02-9.05] | +1.36 | +0.19 |
| 128 | 2048 | 7.71 | 10.95 [10.94-10.96] | +3.24 | 10.84 [10.84-10.86] | +3.13 | +0.11 |

FA3 call args (layer 0) and kernels:
- bs=16 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 1.6us; prepare_varlen_num_blocks_kernel 3.4us; device_kernel 32.2us; FlashAttnFwdCombine 2.1us
- bs=16 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 32.3us; FlashAttnFwdCombine 1.7us
- bs=16 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.5us; prepare_varlen_num_blocks_kernel 3.5us; device_kernel 31.7us; FlashAttnFwdCombine 2.1us
- bs=16 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 31.1us; FlashAttnFwdCombine 1.5us
- bs=16 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.9us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 6.8us
- bs=16 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 3.1us; device_kernel 40.8us; FlashAttnFwdCombine 16.8us
- bs=16 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 33.0us; FlashAttnFwdCombine 1.6us
- bs=16 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 11.0us
- bs=16 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.6us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 42.1us
- bs=16 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.3us; device_kernel 33.2us; FlashAttnFwdCombine 1.8us
- bs=16 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.5us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 14.2us
- bs=16 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 5.2us; prepare_varlen_num_blocks_kernel 3.0us; device_kernel 107.9us
- bs=16 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.5us; device_kernel 36.2us; FlashAttnFwdCombine 1.7us
- bs=16 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 5.0us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 72.5us
- bs=64 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 1.8us; prepare_varlen_num_blocks_kernel 4.1us; device_kernel 106.6us; FlashAttnFwdCombine 1.6us
- bs=64 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 107.5us; FlashAttnFwdCombine 1.6us
- bs=64 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.8us; prepare_varlen_num_blocks_kernel 4.2us; device_kernel 107.5us; FlashAttnFwdCombine 4.7us
- bs=64 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.8us; device_kernel 107.0us; FlashAttnFwdCombine 1.7us
- bs=64 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 6.9us
- bs=64 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.1us; prepare_varlen_num_blocks_kernel 3.8us; device_kernel 122.0us; FlashAttnFwdCombine 60.4us
- bs=64 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 110.0us; FlashAttnFwdCombine 1.5us
- bs=64 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 10.9us
- bs=64 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.7us; prepare_varlen_num_blocks_kernel 3.9us; device_kernel 125.4us
- bs=64 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.7us; device_kernel 109.7us; FlashAttnFwdCombine 1.9us
- bs=64 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.5us; prepare_varlen_num_blocks_kernel 2.6us; device_kernel 14.5us
- bs=64 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 5.6us; prepare_varlen_num_blocks_kernel 3.7us; device_kernel 186.8us
- bs=64 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.8us; device_kernel 111.2us; FlashAttnFwdCombine 1.8us
- bs=64 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 5.2us; prepare_varlen_num_blocks_kernel 3.0us; device_kernel 72.4us
- bs=128 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 4.7us; device_kernel 202.7us; FlashAttnFwdCombine 1.6us
- bs=128 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.0us; device_kernel 207.4us; FlashAttnFwdCombine 1.6us
- bs=128 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.8us; prepare_varlen_num_blocks_kernel 4.7us; device_kernel 208.0us; FlashAttnFwdCombine 8.1us
- bs=128 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.0us; device_kernel 205.6us; FlashAttnFwdCombine 1.7us
- bs=128 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.6us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 6.6us
- bs=128 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.3us; prepare_varlen_num_blocks_kernel 4.9us; device_kernel 231.5us; FlashAttnFwdCombine 115.6us
- bs=128 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.0us; device_kernel 209.5us; FlashAttnFwdCombine 1.7us
- bs=128 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.1us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 11.2us
- bs=128 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.8us; prepare_varlen_num_blocks_kernel 4.5us; device_kernel 231.3us
- bs=128 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.1us; device_kernel 206.8us; FlashAttnFwdCombine 1.5us
- bs=128 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.6us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 14.5us
- bs=128 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 6.1us; prepare_varlen_num_blocks_kernel 4.7us; device_kernel 291.9us
- bs=128 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.2us; device_kernel 213.4us; FlashAttnFwdCombine 1.8us
- bs=128 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 5.1us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 73.3us
