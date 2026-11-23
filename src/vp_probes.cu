// vp_probes.cu — probe kernels loaded by the shim at run time (compiled to PTX: nvcc -arch=sm_90 -ptx vp_probes.cu).
// Record layout per block: {seq, a, b, smid} u64; seq written last after a system fence.

// Clock canary: spin 30 us on globaltimer; a = clock64 delta, b = ns.
extern "C" __global__ void vp_canary(unsigned long long* out, unsigned long long seq) {
  if (threadIdx.x != 0) return;
  unsigned long long g0, g1, c0, c1, sm;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  c0 = clock64();
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); } while (g1 - g0 < 30000);
  c1 = clock64();
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); sm = s;
  unsigned long long* r = out + blockIdx.x * 4;
  r[1] = c1 - c0; r[2] = g1 - g0; r[3] = sm;
  __threadfence_system();
  ((volatile unsigned long long*)r)[0] = seq;
}

// Bandwidth canary: each block streams n4 float4 from DRAM (evict-first loads, rotating offset chosen by
// the host so the data is not L2-resident); a = bytes, b = ns.
extern "C" __global__ void vp_bwprobe(const float4* buf, unsigned long long n4, unsigned long long* out, unsigned long long seq) {
  __shared__ unsigned long long g0;
  if (threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  __syncthreads();
  const float4* p = buf + blockIdx.x * n4;
  float acc = 0;
  for (unsigned long long i = threadIdx.x; i < n4; i += blockDim.x) { float4 v = __ldcs(p + i); acc += v.x + v.y + v.z + v.w; }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long g1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    unsigned long long* r = out + 32 + blockIdx.x * 4;   // second half of the record buffer
    r[1] = n4 * 16; r[2] = g1 - g0; r[3] = s;
    __threadfence_system();
    ((volatile unsigned long long*)r)[0] = seq;
  }
  if (acc == 1234.5f) out[0] = 0;
}
