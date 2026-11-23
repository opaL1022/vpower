kernels 1072, kernel time sum 40.15 ms (base clock), DRAM read 42.34 GB, write 5.59 GB

| module | kernels | DRAM read MB/layer | DRAM write MB/layer | time µs/layer (base clk) | time share | read BW GB/s |
|--|--:|--:|--:|--:|--:|--:|
| mlp:experts | 384 | 688.74 | 110.20 | 477.3 | 57.1% | 1443 |
| attn | 144 | 37.86 | 0.31 | 122.1 | 14.6% | 310 |
| o | 96 | 34.90 | 5.13 | 104.5 | 12.5% | 334 |
| qkv | 96 | 23.28 | 0.64 | 63.0 | 7.5% | 369 |
| layer-other | 192 | 74.36 | 0.14 | 47.6 | 5.7% | 1563 |
| mlp:gate | 48 | 8.93 | 0.00 | 9.5 | 1.1% | 940 |
| mlp:mlp | 96 | 0.55 | 0.00 | 8.1 | 1.0% | 67 |
| outside | 16 | 13.38 | 0.01 | 4.4 | 0.5% | 3042 |

| module | kernel | count | read MB/layer | write MB/layer | µs/layer | share |
|--|--|--:|--:|--:|--:|--:|
| mlp:experts | `fused_moe_kernel` | 96 | 537.57 | 99.82 | 403.6 | 48.2% |
| o | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 48 | 18.12 | 5.13 | 95.4 | 11.4% |
| attn | `cutlass::device_kernel` | 48 | 21.05 | 0.15 | 94.3 | 11.3% |
| qkv | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 48 | 14.88 | 0.64 | 57.0 | 6.8% |
| attn | `at::elementwise_kernel` | 48 | 16.80 | 0.16 | 23.4 | 2.8% |
| layer-other | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnorm` | 95 | 33.24 | 0.00 | 19.8 | 2.4% |
| mlp:experts | `moe_sum_reduce_warp_per_token_vec_kernel` | 48 | 67.12 | 1.43 | 19.5 | 2.3% |
| mlp:experts | `sglang::act_and_mul_kernel` | 48 | 50.34 | 8.91 | 19.1 | 2.3% |
| mlp:experts | `sglang::per_token_group_quant_flat_kernel` | 96 | 33.57 | 0.04 | 17.1 | 2.0% |
| layer-other | `sglang::fused_qknorm_warp` | 48 | 18.88 | 0.00 | 14.7 | 1.8% |
| layer-other | `sglang::fused_rope_store_kernel` | 48 | 22.06 | 0.14 | 12.9 | 1.5% |
| mlp:experts | `moe_align_block_size_kernel` | 48 | 0.08 | 0.00 | 10.7 | 1.3% |

active experts per layer (2048-token prefill): mean 106.7, min 82, max 128 of 128
MoE w13 GEMM DRAM read / (active experts x w13 bytes): median 1.06 [1.05-1.08] (includes gathered activations)
MoE w2  GEMM DRAM read / (active experts x w2 bytes):  median 1.08 [1.07-1.11]
qkv GEMM: DRAM read median 14.88 MB; weight 10.49 MB; fp8 activation 4.19 MB; (read - activation)/weight = 1.02
o GEMM: DRAM read median 18.11 MB; weight 8.39 MB; fp8 activation 8.39 MB; (read - activation)/weight = 1.16
