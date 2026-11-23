kernels 1072, kernel time sum 40.34 ms (base clock), DRAM read 42.35 GB, write 5.59 GB

| module | kernels | DRAM read MB/layer | DRAM write MB/layer | time µs/layer (base clk) | time share | read BW GB/s |
|--|--:|--:|--:|--:|--:|--:|
| mlp:experts | 384 | 689.04 | 110.30 | 480.0 | 57.1% | 1435 |
| attn | 144 | 37.86 | 0.31 | 122.8 | 14.6% | 308 |
| o | 96 | 34.90 | 5.15 | 104.5 | 12.4% | 334 |
| qkv | 96 | 23.28 | 0.64 | 63.6 | 7.6% | 366 |
| layer-other | 192 | 74.36 | 0.14 | 47.6 | 5.7% | 1561 |
| mlp:gate | 48 | 8.93 | 0.00 | 9.6 | 1.1% | 931 |
| mlp:mlp | 96 | 0.55 | 0.00 | 8.0 | 1.0% | 68 |
| outside | 16 | 13.38 | 0.01 | 4.3 | 0.5% | 3078 |

| module | kernel | count | read MB/layer | write MB/layer | µs/layer | share |
|--|--|--:|--:|--:|--:|--:|
| mlp:experts | `fused_moe_kernel` | 96 | 537.87 | 99.82 | 406.4 | 48.4% |
| o | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 48 | 18.11 | 5.15 | 95.4 | 11.4% |
| attn | `cutlass::device_kernel` | 48 | 21.05 | 0.15 | 95.0 | 11.3% |
| qkv | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 48 | 14.88 | 0.64 | 57.6 | 6.9% |
| attn | `at::elementwise_kernel` | 48 | 16.80 | 0.16 | 23.5 | 2.8% |
| layer-other | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnorm` | 95 | 33.24 | 0.00 | 19.7 | 2.3% |
| mlp:experts | `moe_sum_reduce_warp_per_token_vec_kernel` | 48 | 67.12 | 1.47 | 19.5 | 2.3% |
| mlp:experts | `sglang::act_and_mul_kernel` | 48 | 50.34 | 8.97 | 19.0 | 2.3% |
| mlp:experts | `sglang::per_token_group_quant_flat_kernel` | 96 | 33.57 | 0.04 | 17.1 | 2.0% |
| layer-other | `sglang::fused_qknorm_warp` | 48 | 18.88 | 0.00 | 14.8 | 1.8% |
| layer-other | `sglang::fused_rope_store_kernel` | 48 | 22.06 | 0.14 | 12.9 | 1.5% |
| mlp:experts | `moe_align_block_size_kernel` | 48 | 0.08 | 0.00 | 10.7 | 1.3% |

active experts per layer (2048-token prefill): mean 106.7, min 82, max 128 of 128
MoE w13 GEMM DRAM read / (active experts x w13 bytes): median 1.06 [1.05-1.07] (includes gathered activations)
MoE w2  GEMM DRAM read / (active experts x w2 bytes):  median 1.08 [1.07-1.11]
qkv GEMM: DRAM read median 14.88 MB; weight 10.49 MB; fp8 activation 4.19 MB; (read - activation)/weight = 1.02
o GEMM: DRAM read median 18.11 MB; weight 8.39 MB; fp8 activation 8.39 MB; (read - activation)/weight = 1.16
