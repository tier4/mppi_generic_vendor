#pragma once
#include <mppi/utils/gpu_err_chk.cuh>
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>

namespace mppi
{
namespace kernels
{
/** Check the actual kernel, device, block and total shared memory before selecting a fast path.
 * Cache host metadata only, never CUDA resources. Configure the maximum allowance once per
 * kernel/device, so callers requesting smaller blocks do not lower another launch's limit.
 */
template <class Kernel>
inline bool supportsKernelLaunch(Kernel kernel, int threads, size_t dynamic_bytes)
{
  using Key = std::tuple<const void*, int, int, size_t>;
  static std::mutex mutex;
  static std::map<Key, bool> cache;
  int device = 0;
  HANDLE_ERROR(cudaGetDevice(&device));
  const Key key{ reinterpret_cast<const void*>(kernel), device, threads, dynamic_bytes };
  const std::lock_guard<std::mutex> lock(mutex);
  const auto found = cache.find(key);
  if (found != cache.end())
    return found->second;
  cudaDeviceProp prop{};
  cudaFuncAttributes attr{};
  HANDLE_ERROR(cudaGetDeviceProperties(&prop, device));
  HANDLE_ERROR(cudaFuncGetAttributes(&attr, kernel));
  bool supported = threads > 0 && threads <= prop.maxThreadsPerBlock && threads <= attr.maxThreadsPerBlock;
  const size_t limit = std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin);
  supported = supported && attr.sharedSizeBytes <= limit && dynamic_bytes <= limit - attr.sharedSizeBytes;
  if (supported && dynamic_bytes + attr.sharedSizeBytes > prop.sharedMemPerBlock)
  {
    const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(limit - attr.sharedSizeBytes));
    supported = status == cudaSuccess;
    if (!supported)
      cudaGetLastError();
  }
  if (supported)
  {
    int blocks = 0;
    const auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, dynamic_bytes);
    supported = status == cudaSuccess && blocks > 0;
    if (status != cudaSuccess)
      cudaGetLastError();
  }
  cache.emplace(key, supported);
  return supported;
}
}  // namespace kernels
}  // namespace mppi
