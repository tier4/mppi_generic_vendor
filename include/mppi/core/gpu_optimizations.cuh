#pragma once
/**
 * GPU fast paths of the split rollout and the colored-noise sampler.
 *
 * Every path but kWideMinMaxWeight computes bitwise the same results as the code it replaces, and all
 * of them are on by default. The original kernels stay as the reference implementation: they run
 * whenever a path's preconditions do not hold, and tests select them with setGpuOptimizations() to
 * check that the fast paths match them. Applications keep the default.
 */

namespace mppi
{
namespace kernels
{
enum GpuOptimization : unsigned
{
  /// Coalesced, one-thread-per-element configureFrequencyNoise.
  kCoalescedNoise = 1U << 0U,
  /// rearrangeNoise + setGaussianControls in one kernel (two controls, one distribution).
  kFusedNoiseControls = 1U << 1U,
  /// minMaxWeightKernel on at least 1024 threads instead of 256. Its float sums are then added in a
  /// different order, so the weights differ by rounding (the only path that is not bitwise identical).
  kWideMinMaxWeight = 1U << 2U,
};

/// Every fast path (the default).
constexpr unsigned kAllGpuOptimizations = kCoalescedNoise | kFusedNoiseControls | kWideMinMaxWeight;

namespace detail
{
inline unsigned& gpuOptimizationMask()
{
  static unsigned mask = kAllGpuOptimizations;
  return mask;
}
}  // namespace detail

/// Selects a subset of the fast paths, process-wide (tests: 0 = the reference kernels). Call it
/// while no MPPI kernels are running.
inline void setGpuOptimizations(unsigned mask)
{
  detail::gpuOptimizationMask() = mask;
}

/// The active GpuOptimization mask (default kAllGpuOptimizations).
inline unsigned gpuOptimizations()
{
  return detail::gpuOptimizationMask();
}
}  // namespace kernels
}  // namespace mppi
