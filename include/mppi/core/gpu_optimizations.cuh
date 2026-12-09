#pragma once
/**
 * GPU fast paths of the split rollout and the colored-noise sampler.
 *
 * All paths are requested by default. Effective dispatch also requires compatible model/cost/
 * sampler contracts, supported compiler arithmetic and sufficient kernel/device resources.
 * The reference kernels run when those conditions are not met. Exactness is relative to the
 * supported arithmetic contract, not a promise for arbitrary compiler flags or geometry.
 */

// NVCC exposes no reliable macro for --fmad/--prec-div. The embedding build must
// certify default contraction, precise division and gradual underflow; otherwise use
// the reference two-pass sampler. Reconfigure when CUDA flags change.
#ifndef MPPI_FUSED_NOISE_PRECISE_MATH
#define MPPI_FUSED_NOISE_PRECISE_MATH 0
#endif

namespace mppi
{
namespace kernels
{
enum GpuOptimization : unsigned
{
  /// Coalesced, one-thread-per-element configureFrequencyNoise / rearrangeNoise.
  kCoalescedNoise = 1U << 0U,
  /// rearrangeNoise + setGaussianControls in one kernel (two controls, one distribution).
  kFusedNoiseControls = 1U << 1U,
  /// minMaxWeightKernel with the costs staged through shared memory.
  kStagedMinMaxWeight = 1U << 2U,
  /// rolloutCostFlatKernel (one thread per (rollout, timestep)) + a separate exact reduction.
  kFlatCost = 1U << 3U,
  /// The terminal costs on num_rollouts extra flat cost threads instead of on each rollout's last-step
  /// thread, so they no longer diverge the warps of the last timesteps. Needs kFlatCost.
  kDenseTerminalCost = 1U << 4U,
  /// CustomRolloutDynamics replaces rolloutDynamicsKernel where the model provides one.
  kRegisterDynamics = 1U << 5U,
  /// Dynamics in time chunks on a high-priority stream, overlapping the cost of the previous chunk; the
  /// dynamics write the cost's CompactCostOutputs. Needs kFlatCost and kRegisterDynamics.
  kTimePipeline = 1U << 6U,
};

/// Every fast path (the default).
constexpr unsigned kAllGpuOptimizations = kCoalescedNoise | kFusedNoiseControls | kStagedMinMaxWeight | kFlatCost |
                                          kDenseTerminalCost | kRegisterDynamics | kTimePipeline;

/// Number of time chunks of kTimePipeline.
constexpr int kTimePipelineChunks = 4;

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
/** Restore the caller's mask even if a diagnostic run throws. Exclusive host use only. */
class ScopedGpuOptimizations
{
public:
  explicit ScopedGpuOptimizations(unsigned mask) : previous_(gpuOptimizations())
  {
    setGpuOptimizations(mask);
  }
  ~ScopedGpuOptimizations()
  {
    setGpuOptimizations(previous_);
  }
  ScopedGpuOptimizations(const ScopedGpuOptimizations&) = delete;
  ScopedGpuOptimizations& operator=(const ScopedGpuOptimizations&) = delete;

private:
  unsigned previous_;
};
}  // namespace kernels
}  // namespace mppi
