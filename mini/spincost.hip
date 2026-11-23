#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void vp_spin(unsigned long long ticks) {
  if (threadIdx.x == 0) { unsigned long long t0 = wall_clock64(); while (wall_clock64() - t0 < ticks) __builtin_amdgcn_s_sleep(2); }
}
__global__ void k_small(float* o) { if (threadIdx.x == 0) o[blockIdx.x] += 1.f; }
int main() {
  float* o; hipMalloc(&o, 4096 * 4);
  hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
  for (int w = 0; w < 100; ++w) k_small<<<64, 64>>>(o);
  hipDeviceSynchronize();
  float ms0, ms1, ms2;
  hipEventRecord(a); for (int i = 0; i < 2000; ++i) k_small<<<64, 64>>>(o); hipEventRecord(b); hipEventSynchronize(b); hipEventElapsedTime(&ms0, a, b);
  hipEventRecord(a); for (int i = 0; i < 2000; ++i) { k_small<<<64, 64>>>(o); vp_spin<<<1, 64>>>(0); } hipEventRecord(b); hipEventSynchronize(b); hipEventElapsedTime(&ms1, a, b);
  hipEventRecord(a); for (int i = 0; i < 2000; ++i) { k_small<<<64, 64>>>(o); vp_spin<<<1, 64>>>(10000); } hipEventRecord(b); hipEventSynchronize(b); hipEventElapsedTime(&ms2, a, b);
  printf("small only: %.2f us/iter; +spin(0): %.2f us/iter -> spin cost %.2f us; +spin(100us): %.2f us/iter -> excess %.2f us\n",
         ms0 * 1000 / 2000, ms1 * 1000 / 2000, (ms1 - ms0) * 1000 / 2000, ms2 * 1000 / 2000, (ms2 - ms0) * 1000 / 2000 - 100.0);
  return 0;
}
