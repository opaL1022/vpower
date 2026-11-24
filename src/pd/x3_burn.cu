// x3_burn.cu -- power-only interferer for X3 (cont.): register-only bf16 tensor-core MMA loop (no global/shared memory
// traffic in the loop), launched on a caller-given stream (a green-context stream -> only that partition's SMs).
// Used to separate "power cap" from "HBM/L2 interference" when decode and prefill run concurrently.
// Build: nvcc -O3 -arch=sm_90a -shared -Xcompiler -fPIC x3_burn.cu -o x3_burn.so
#include <cuda_runtime.h>
__global__ void k_burn(int iters, float* out) {
  unsigned a0 = 0x3f803f80u ^ threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = 0x3f803f80u, b1 = b0 ^ blockIdx.x;
  float c[4][4] = {};
  for (int i = 0; i < iters; ++i) {
    a0 ^= (unsigned)i * 0x9E3779B9u; a2 ^= a0 >> 3; b1 ^= a0;   // toggle operands (more switching -> more power)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float s = 0; for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) s += c[j][k];
  if (s == 1234.5f) out[blockIdx.x] = s;
}
// memory-only interferer: one streaming pass of 16-B loads over `bytes` (no math beyond an xor)
__global__ void k_stream(const uint4* __restrict__ p, size_t n16, unsigned* out) {
  unsigned acc = 0; size_t nth = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += nth * 4) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { size_t j = i + u * nth; v[u] = j < n16 ? __ldcg(p + j) : make_uint4(0, 0, 0, 0); }
#pragma unroll
    for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x12345678u) out[blockIdx.x] = acc;
}
extern "C" int vp_stream(unsigned long long stream, int nsm, unsigned long long buf, unsigned long long bytes, unsigned long long out) {
  k_stream<<<nsm * 2, 1024, 0, (cudaStream_t)stream>>>((const uint4*)buf, bytes / 16, (unsigned*)out);
  return (int)cudaGetLastError();
}
extern "C" int vp_burn(unsigned long long stream, int blocks, int iters, unsigned long long out) {
  k_burn<<<blocks, 128, 0, (cudaStream_t)stream>>>(iters, (float*)out);
  return (int)cudaGetLastError();
}
