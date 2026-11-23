
### attention: fused (mixed-batch FA3 extend) vs split (decode via DECODE path + prefill via prefill-only extend), 48/36 layers, ms (median [min-max]); invalid 0
| bs | n | D alone | fused | fused − D | split | split − D | fused − split |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 0 | 1.37 | 1.47 [1.47-1.48] | +0.11 | — | +0.00 | +0.00 |
| 16 | 16 | 1.36 | 1.59 [1.58-1.59] | +0.22 | 2.04 [2.04-2.05] | +0.68 | -0.46 |
| 16 | 32 | 1.36 | 1.62 [1.61-1.62] | +0.26 | 2.04 [2.04-2.05] | +0.68 | -0.43 |
| 16 | 64 | 1.37 | 1.74 [1.74-1.75] | +0.37 | 2.07 [2.06-2.07] | +0.70 | -0.33 |
| 16 | 128 | 1.37 | 1.95 [1.95-1.96] | +0.59 | 2.09 [2.08-2.10] | +0.72 | -0.13 |
| 16 | 256 | 1.37 | 2.39 [2.38-2.39] | +1.02 | 2.18 [2.17-2.20] | +0.82 | +0.20 |
| 16 | 512 | 1.36 | 1.96 [1.96-1.96] | +0.60 | 2.41 [2.40-2.41] | +1.05 | -0.45 |
| 16 | 1024 | 1.37 | 2.40 [2.40-2.41] | +1.03 | 3.03 [3.02-3.04] | +1.66 | -0.63 |
| 16 | 2048 | 1.38 | 4.74 [4.73-4.74] | +3.36 | 5.34 [5.34-5.35] | +3.96 | -0.60 |
| 64 | 0 | 3.14 | 3.27 [3.27-3.28] | +0.13 | — | +0.00 | +0.00 |
| 64 | 16 | 3.14 | 3.69 [3.69-3.70] | +0.55 | 3.85 [3.85-3.85] | +0.71 | -0.16 |
| 64 | 32 | 3.15 | 3.86 [3.85-3.86] | +0.71 | 3.86 [3.85-3.86] | +0.71 | -0.00 |
| 64 | 64 | 3.14 | 4.16 [4.16-4.17] | +1.02 | 3.88 [3.88-3.89] | +0.74 | +0.28 |
| 64 | 128 | 3.14 | 4.79 [4.79-4.80] | +1.65 | 3.92 [3.91-3.92] | +0.78 | +0.87 |
| 64 | 256 | 3.15 | 5.97 [5.97-5.98] | +2.83 | 4.02 [4.02-4.02] | +0.87 | +1.95 |
| 64 | 512 | 3.16 | 3.86 [3.86-3.87] | +0.71 | 4.26 [4.26-4.27] | +1.10 | -0.40 |
| 64 | 1024 | 3.15 | 4.64 [4.64-4.65] | +1.49 | 4.90 [4.89-4.91] | +1.75 | -0.26 |
| 64 | 2048 | 3.15 | 6.92 [6.91-6.92] | +3.77 | 7.20 [7.19-7.21] | +4.05 | -0.28 |
| 128 | 0 | 5.58 | 5.73 [5.72-5.73] | +0.15 | — | +0.00 | +0.00 |
| 128 | 16 | 5.58 | 6.60 [6.59-6.61] | +1.02 | 6.29 [6.28-6.31] | +0.72 | +0.31 |
| 128 | 32 | 5.58 | 6.92 [6.91-6.93] | +1.34 | 6.28 [6.28-6.29] | +0.71 | +0.64 |
| 128 | 64 | 5.57 | 7.50 [7.49-7.50] | +1.93 | 6.32 [6.32-6.33] | +0.75 | +1.17 |
| 128 | 128 | 5.58 | 8.62 [8.61-8.63] | +3.03 | 6.35 [6.35-6.36] | +0.77 | +2.26 |
| 128 | 256 | 5.59 | 10.80 [10.80-10.81] | +5.21 | 6.47 [6.47-6.48] | +0.88 | +4.33 |
| 128 | 512 | 5.58 | 6.50 [6.49-6.51] | +0.92 | 6.68 [6.68-6.69] | +1.10 | -0.18 |
| 128 | 1024 | 5.57 | 7.26 [7.25-7.26] | +1.69 | 7.32 [7.31-7.33] | +1.74 | -0.06 |
| 128 | 2048 | 5.58 | 9.49 [9.48-9.49] | +3.91 | 9.63 [9.61-9.64] | +4.05 | -0.14 |

FA3 call args (layer 0) and kernels:
- bs=16 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 1.5us; prepare_varlen_num_blocks_kernel 3.2us; device_kernel 19.5us; FlashAttnFwdCombine 3.1us
- bs=16 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 17.9us; FlashAttnFwdCombine 2.9us
- bs=16 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 3.3us; device_kernel 20.6us; FlashAttnFwdCombine 3.4us
- bs=16 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.7us; device_kernel 18.8us; FlashAttnFwdCombine 2.9us
- bs=16 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.5us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 8.6us
- bs=16 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 3.0us; device_kernel 26.6us; FlashAttnFwdCombine 19.7us
- bs=16 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.5us; device_kernel 20.6us; FlashAttnFwdCombine 2.5us
- bs=16 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 2.7us; device_kernel 10.9us
- bs=16 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.2us; prepare_varlen_num_blocks_kernel 3.1us; device_kernel 31.3us
- bs=16 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.5us; device_kernel 17.8us; FlashAttnFwdCombine 2.8us
- bs=16 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.2us; prepare_varlen_num_blocks_kernel 3.0us; device_kernel 14.5us
- bs=16 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.6us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 90.1us
- bs=16 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 22.8us; FlashAttnFwdCombine 3.0us
- bs=16 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.6us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 72.5us
- bs=64 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 4.0us; device_kernel 56.8us; FlashAttnFwdCombine 1.6us
- bs=64 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 57.5us; FlashAttnFwdCombine 1.6us
- bs=64 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 4.1us; device_kernel 64.5us; FlashAttnFwdCombine 5.3us
- bs=64 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.6us; device_kernel 58.4us; FlashAttnFwdCombine 2.1us
- bs=64 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 8.6us
- bs=64 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 4.1us; device_kernel 67.7us; FlashAttnFwdCombine 63.1us
- bs=64 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.8us; device_kernel 58.2us; FlashAttnFwdCombine 1.8us
- bs=64 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 1.9us; prepare_varlen_num_blocks_kernel 2.9us; device_kernel 10.8us
- bs=64 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.2us; prepare_varlen_num_blocks_kernel 3.9us; device_kernel 69.0us
- bs=64 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.1us; device_kernel 60.4us; FlashAttnFwdCombine 1.9us
- bs=64 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.1us; prepare_varlen_num_blocks_kernel 3.0us; device_kernel 14.3us
- bs=64 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.7us; prepare_varlen_num_blocks_kernel 3.5us; device_kernel 136.6us
- bs=64 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.9us; device_kernel 62.1us; FlashAttnFwdCombine 1.7us
- bs=64 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.5us; prepare_varlen_num_blocks_kernel 2.7us; device_kernel 73.1us
- bs=128 n=0 mix: max_seqlen_q=1 num_splits=0 sched_meta=False | store_kvcache 1.7us; prepare_varlen_num_blocks_kernel 4.6us; device_kernel 108.8us; FlashAttnFwdCombine 1.7us
- bs=128 n=0 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.8us; device_kernel 108.8us; FlashAttnFwdCombine 1.6us
- bs=128 n=16 mix: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.9us; prepare_varlen_num_blocks_kernel 4.9us; device_kernel 122.2us; FlashAttnFwdCombine 8.9us
- bs=128 n=16 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.1us; device_kernel 109.1us; FlashAttnFwdCombine 1.7us
- bs=128 n=16 P: max_seqlen_q=16 num_splits=0 sched_meta=False | store_kvcache 1.5us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 8.5us
- bs=128 n=256 mix: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 1.9us; prepare_varlen_num_blocks_kernel 5.1us; device_kernel 123.1us; FlashAttnFwdCombine 117.0us
- bs=128 n=256 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 2.0us; device_kernel 110.8us; FlashAttnFwdCombine 1.7us
- bs=128 n=256 P: max_seqlen_q=256 num_splits=0 sched_meta=False | store_kvcache 2.0us; prepare_varlen_num_blocks_kernel 2.7us; device_kernel 10.8us
- bs=128 n=512 mix: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.2us; prepare_varlen_num_blocks_kernel 4.5us; device_kernel 127.1us
- bs=128 n=512 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.8us; device_kernel 110.6us; FlashAttnFwdCombine 1.8us
- bs=128 n=512 P: max_seqlen_q=512 num_splits=0 sched_meta=False | store_kvcache 2.1us; prepare_varlen_num_blocks_kernel 2.8us; device_kernel 14.3us
- bs=128 n=2048 mix: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.7us; prepare_varlen_num_blocks_kernel 4.4us; device_kernel 189.0us
- bs=128 n=2048 D: max_seqlen_q=1 num_splits=0 sched_meta=True | store_kvcache 1.7us; device_kernel 113.6us; FlashAttnFwdCombine 1.5us
- bs=128 n=2048 P: max_seqlen_q=2048 num_splits=0 sched_meta=False | store_kvcache 3.5us; prepare_varlen_num_blocks_kernel 2.7us; device_kernel 72.7us

### MoE replay (48 layers, ms; median [min-max]); Δ vs decode-only split into coverage (same config) and config/padding
| bs | n | M | BLOCK_M mix／dec | padded rows mix／with dec cfg／dec-only (layer mean) | dec-only | mix, dec config | mix, default | Δtotal | Δcoverage | Δconfig |
|--:|--:|--:|--|--|--:|--:|--:|--:|--:|--:|
| 16 | 0 | 16 | 16／16 | 841／841／841 (real 128) | 2.26 [2.25-2.27] | 2.26  | 2.26 [2.25-2.28] | -0.00 | -0.00 | +0.00 |
| 16 | 16 | 32 | 16／16 | 1105／1105／841 (real 256) | 2.25 [2.24-2.25] | 2.39 [2.39-2.40] | 2.33 [2.32-2.35] | +0.08 | +0.14 | -0.06 |
| 16 | 32 | 48 | 16／16 | 1196／1196／841 (real 384) | 2.25 [2.25-2.26] | 2.84  | 2.84 [2.50-7.14] | +0.58 | +0.58 | +0.00 |
| 16 | 64 | 80 | 16／16 | 1450／1450／841 (real 640) | 2.25 [2.24-2.25] | 2.86 [2.85-2.89] | 2.86 [2.84-2.91] | +0.60 | +0.61 | -0.00 |
| 16 | 128 | 144 | 16／16 | 1970／1970／841 (real 1152) | 2.26 [2.26-2.27] | 3.97 [3.96-3.97] | 4.11 [4.10-4.14] | +1.85 | +1.71 | +0.14 |
| 16 | 256 | 272 | 64／16 | 6079／2956／841 (real 2176) | 2.25 [2.25-2.26] | 5.86 [5.85-5.88] | 3.77 [3.76-3.87] | +1.52 | +3.60 | -2.08 |
| 16 | 512 | 528 | 64／16 | 8528／5099／841 (real 4224) | 2.26 [2.25-2.27] | 9.17 [9.15-9.21] | 5.67 [5.66-5.77] | +3.41 | +6.91 | -3.50 |
| 16 | 1024 | 1040 | 64／16 | 12391／9203／841 (real 8320) | 2.27 [2.27-2.27] | 16.32 [16.32-16.41] | 9.13 [9.13-9.35] | +6.87 | +14.06 | -7.19 |
| 16 | 2048 | 2064 | 64／16 | 20661／17419／841 (real 16512) | 2.25 [2.25-2.26] | 30.80 [30.75-30.95] | 15.94 [15.90-16.41] | +13.69 | +28.55 | -14.86 |
| 64 | 0 | 64 | 16／16 | 1450／1450／1450 (real 512) | 2.59 [2.58-2.62] | 2.59  | 2.59 [2.59-2.64] | +0.00 | +0.00 | +0.00 |
| 64 | 16 | 80 | 16／16 | 1603／1603／1450 (real 640) | 2.60 [2.59-2.63] | 3.13  | 3.13 [2.86-6.22] | +0.53 | +0.53 | +0.00 |
| 64 | 32 | 96 | 16／16 | 1684／1684／1450 (real 768) | 2.58 [2.58-2.61] | 3.67  | 3.67 [3.35-7.69] | +1.09 | +1.09 | +0.00 |
| 64 | 64 | 128 | 16／16 | 1997／1997／1450 (real 1024) | 2.60 [2.60-2.61] | 3.62 [3.60-3.64] | 3.83 [3.82-3.89] | +1.22 | +1.01 | +0.21 |
| 64 | 128 | 192 | 16／16 | 2472／2472／1450 (real 1536) | 2.58 [2.58-2.58] | 4.61 [4.60-4.66] | 4.73 [4.71-4.81] | +2.15 | +2.03 | +0.12 |
| 64 | 256 | 320 | 64／16 | 7097／3457／1450 (real 2560) | 2.61 [2.61-2.62] | 6.37 [6.36-6.46] | 3.88 [3.85-4.17] | +1.27 | +3.76 | -2.49 |
| 64 | 512 | 576 | 64／16 | 9199／5550／1450 (real 4608) | 2.59 [2.59-2.59] | 10.00 [9.98-10.09] | 5.76 [5.75-5.99] | +3.17 | +7.41 | -4.24 |
| 64 | 1024 | 1088 | 64／16 | 12952／9609／1450 (real 8704) | 2.62 [2.62-2.62] | 17.28 [17.25-17.37] | 9.28 [9.28-9.50] | +6.66 | +14.66 | -8.00 |
| 64 | 2048 | 2112 | 64／16 | 21277／17839／1450 (real 16896) | 2.58 [2.58-2.59] | 31.99 [31.92-32.05] | 16.11 [16.07-16.26] | +13.53 | +29.41 | -15.88 |
| 128 | 0 | 128 | 16／16 | 2035／2035／2035 (real 1024) | 3.82 [3.82-3.88] | 3.83  | 3.83 [3.82-3.90] | +0.00 | +0.00 | +0.00 |
| 128 | 16 | 144 | 16／16 | 2198／2198／2035 (real 1152) | 3.83 [3.83-3.88] | 4.23  | 4.23 [4.12-7.47] | +0.39 | +0.39 | +0.00 |
| 128 | 32 | 160 | 16／16 | 2309／2309／2035 (real 1280) | 3.83 [3.83-3.88] | 4.53  | 4.53 [4.26-8.63] | +0.69 | +0.69 | +0.00 |
| 128 | 64 | 192 | 16／16 | 2561／2561／2035 (real 1536) | 3.82 [3.81-3.87] | 5.20  | 5.20 [4.74-9.66] | +1.38 | +1.38 | +0.00 |
| 128 | 128 | 256 | 64／16 | 7313／3057／2035 (real 2048) | 3.82 [3.81-3.83] | 5.45 [5.44-5.48] | 3.53 [3.53-3.60] | -0.29 | +1.63 | -1.92 |
| 128 | 256 | 384 | 64／16 | 8151／4088／2035 (real 3072) | 3.82 [3.82-3.83] | 7.42 [7.40-7.43] | 4.45 [4.44-4.52] | +0.63 | +3.60 | -2.97 |
| 128 | 512 | 640 | 64／16 | 10005／6139／2035 (real 5120) | 3.83 [3.82-3.84] | 11.11 [11.11-11.19] | 5.95 [5.94-6.11] | +2.12 | +7.28 | -5.17 |
| 128 | 1024 | 1152 | 64／16 | 13869／10196／2035 (real 9216) | 3.82 [3.81-3.83] | 18.84 [18.82-18.91] | 9.51 [9.48-9.68] | +5.69 | +15.02 | -9.33 |
| 128 | 2048 | 2176 | 64／16 | 21955／18385／2035 (real 17408) | 3.83 [3.83-3.84] | 34.47 [34.46-34.56] | 16.65 [16.63-16.90] | +12.82 | +30.65 | -17.82 |
