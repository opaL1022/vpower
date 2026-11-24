=== pdpriogo_p256_v3
prefill stream: solo 29, load 29; decode = every other stream
| prefill kernel | grid | solo n / p50 us | load: overlap 0% | 1-50% | 50-90% | >=90% | stretch (>=90% / solo) |
|--|--:|--|--|--|--|--|--:|
| fused_moe_kernel | 4980 | 288 / 186.2 | 99 / 181.9 | 1 / 214.6 | 1460 / 268.8 | 213 / 279.1 | x1.50 |
| fused_moe_kernel | 6640 | 288 / 106.7 | 98 / 103.2 | 14 / 109.4 | 474 / 153.0 | 1187 / 189.8 | x1.78 |
| fused_moe_kernel | 8436 | — | 1 / 339.5 | — | 225 / 466.8 | 14 / 486.2 | xnan |
| fused_moe_kernel | 5748 | — | 4 / 221.4 | 1 / 219.2 | 259 / 309.3 | 19 / 316.1 | xnan |
| act_and_mul_kernel | 9960 | 288 / 27.3 | 99 / 27.5 | 9 / 28.8 | 348 / 28.5 | 1317 / 41.0 | x1.50 |
| fused_moe_kernel | 12276 | — | — | — | 91 / 732.6 | 5 / 726.9 | xnan |
| fused_moe_kernel | 11248 | — | 1 / 187.0 | — | 47 / 241.0 | 192 / 306.2 | xnan |
| fused_moe_kernel | 7664 | — | 5 / 125.6 | 1 / 126.7 | 102 / 203.6 | 175 / 217.4 | xnan |
| fused_qknorm_warp | 2112 | 384 / 11.2 | 108 / 11.3 | 672 / 12.1 | 987 / 14.9 | 817 / 28.6 | x2.54 |
| moe_sum_reduce_warp_per_token_vec_kernel | 2304 | 288 / 22.5 | 98 / 22.6 | 23 / 24.2 | 1113 / 27.0 | 539 / 26.9 | x1.20 |

| decode kernel | grid | decode-alone n / p50 us | load, no prefill overlap | load, >=90% prefill overlap | stretch |
|--|--:|--|--|--|--:|
| _vp_dec_kernel | 128 | — | 8682 / 51.1 | 5307 / 82.5 | x1.62 |
| fused_moe_kernel | 3288 | — | 8743 / 42.9 | 3440 / 50.4 | x1.17 |
| sm90_fp8_gemm_1d2d_impl | 132 | 82444 / 6.9 | 29564 / 7.5 | 17350 / 11.8 | x1.57 |
| fused_moe_kernel | 2192 | — | 8765 / 24.0 | 4251 / 30.9 | x1.29 |
| act_and_mul_kernel | 822 | — | 8738 / 14.4 | 5628 / 16.4 | x1.14 |
| device_kernel | 132 | 2640 / 7.0 | 5127 / 23.1 | 3254 / 26.1 | x1.13 |
| kernel_cutlass_kernel_flashinfernormkern | 8 | — | 17995 / 2.9 | 10756 / 5.6 | x1.89 |
| fused_moe_kernel | 3072 | 768 / 24.4 | 2186 / 32.7 | 994 / 30.2 | x0.92 |
=== pdspread40go_p256_auto
prefill stream: solo 783, load 143; decode = every other stream
| prefill kernel | grid | solo n / p50 us | load: overlap 0% | 1-50% | 50-90% | >=90% | stretch (>=90% / solo) |
|--|--:|--|--|--|--|--|--:|
| fused_moe_kernel | 4980 | — | 3 / 256.4 | — | 28 / 270.2 | 1505 / 279.3 | xnan |
| fused_moe_kernel | 6640 | — | 3 / 146.2 | — | 21 / 154.0 | 1512 / 156.9 | xnan |
| fused_moe_kernel | 8436 | — | — | 1 / 451.6 | 12 / 487.4 | 371 / 488.6 | xnan |
| fused_moe_kernel | 11248 | — | 1 / 243.3 | — | 11 / 270.8 | 372 / 268.5 | xnan |
| fused_moe_kernel | 5748 | — | — | — | 7 / 325.8 | 281 / 329.5 | xnan |
| fused_qknorm_warp | 2112 | — | 4 / 15.2 | 10 / 16.0 | 311 / 16.6 | 2154 / 22.7 | xnan |
| fused_rope_store_kernel | 2112 | — | 4 / 13.2 | 10 / 14.6 | 266 / 13.8 | 2199 / 21.7 | xnan |
| fused_moe_kernel | 12276 | — | — | — | — | 78 / 765.5 | xnan |
| act_and_mul_kernel | 9960 | — | 3 / 29.4 | 6 / 30.2 | 237 / 30.7 | 1290 / 36.4 | xnan |
| fused_moe_kernel | 7664 | — | — | — | 2 / 180.2 | 286 / 182.4 | xnan |

| decode kernel | grid | decode-alone n / p50 us | load, no prefill overlap | load, >=90% prefill overlap | stretch |
|--|--:|--|--|--|--:|
| fused_moe_kernel | 3288 | — | 6275 / 44.9 | 5392 / 82.6 | x1.84 |
| sm90_fp8_gemm_1d2d_impl | 132 | 83180 / 6.9 | 26276 / 7.5 | 20077 / 21.2 | x2.82 |
| vp6_kernel | 128 | — | 2070 / 50.0 | 5011 / 66.6 | x1.33 |
| fused_moe_kernel | 2192 | — | 6318 / 25.6 | 5215 / 47.5 | x1.85 |
| device_kernel | 132 | 2784 / 7.2 | 4581 / 23.7 | 4095 / 47.5 | x2.01 |
| _vp_dec_kernel | 128 | — | 4192 / 51.2 | 583 / 72.4 | x1.42 |
| fused_moe_kernel | 3384 | — | 2135 / 44.5 | 481 / 91.3 | x2.05 |
| act_and_mul_kernel | 822 | — | 6288 / 13.3 | 5487 / 9.7 | x0.72 |
