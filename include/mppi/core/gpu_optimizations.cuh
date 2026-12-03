#pragma once
/**
 * Opt-in GPU fast paths of the split rollout and the colored-noise sampler.
 *
 * Every path computes bitwise the same results as the code it replaces (the original kernels stay as
 * the reference implementation and are used whenever a path is off or its preconditions do not hold),
 * except kCompactOutputsRounded, which rounds some rollout outputs (see CompactCostOutputs).
 *
 * The mask is process-wide. An application selects it with setGpuOptimizations(); the environment
 * variable MPPI_GPU_OPT (decimal mask), when set, overrides that choice, for benchmarking and A/B
 * comparisons. MPPI_TCHUNKS likewise overrides the number of time chunks of kTimePipeline.
 */
#include <cstdlib>

namespace mppi
{
namespace kernels
{
enum GpuOptimization : unsigned
{
  /// Model-defined (see the model's documentation); not interpreted by this library.
  kGpuOptModelBit1 = 1U,
  kGpuOptModelBit2 = 2U,
  /// CustomRolloutDynamics replaces rolloutDynamicsKernel where the model provides one.
  kRegisterDynamics = 4U,
  /// Coalesced, one-thread-per-element configureFrequencyNoise / rearrangeNoise.
  kCoalescedNoise = 8U,
  /// rolloutCostFlatKernel (one thread per (rollout, timestep)) + a separate exact reduction.
  kFlatCost = 16U,
  /// rearrangeNoise + setGaussianControls in one kernel (two controls, one distribution).
  kFusedNoiseControls = 32U,
  /// minMaxWeightKernel with the costs staged through shared memory.
  kStagedMinMaxWeight = 128U,
  /// The flat cost's reduction with one thread per rollout (same tree, same order).
  kPerRolloutCostReduce = 256U,
  /// Compact rollout outputs between dynamics and cost, rebuilt exactly (CompactCostOutputs mode 1).
  kCompactOutputsExact = 1024U,
  /// Compact rollout outputs, ROUNDED (CompactCostOutputs mode 2). Not bitwise identical.
  kCompactOutputsRounded = 2048U,
  /// Dynamics in time chunks on a high-priority stream, overlapping the cost of the previous chunk.
  /// Needs kFlatCost, kRegisterDynamics and a compact output mode.
  kTimePipeline = 4096U,
  /// With kTimePipeline: the last chunk's terminal costs on num_rollouts extra threads instead of on
  /// each rollout's last-step thread, so they no longer diverge the warps of the last time steps.
  kDenseTerminalCost = 16384U,
};

/// The bitwise-identical set: everything above but the model bits and kCompactOutputsRounded.
constexpr unsigned kExactGpuOptimizations = kRegisterDynamics | kCoalescedNoise | kFlatCost | kFusedNoiseControls |
                                            kStagedMinMaxWeight | kPerRolloutCostReduce | kCompactOutputsExact |
                                            kTimePipeline | kDenseTerminalCost;

namespace detail
{
inline bool envInt(const char* name, int& value)
{
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0')
  {
    return false;
  }
  value = std::atoi(v);
  return true;
}

inline unsigned& gpuOptimizationMask()
{
  static unsigned mask = 0U;
  return mask;
}

inline int& gpuOptimizationTimeChunks()
{
  static int chunks = 4;
  return chunks;
}
}  // namespace detail

/// Selects the fast paths (a GpuOptimization mask) unless MPPI_GPU_OPT overrides it.
inline void setGpuOptimizations(unsigned mask, int time_chunks = 4)
{
  detail::gpuOptimizationMask() = mask;
  detail::gpuOptimizationTimeChunks() = time_chunks;
}

/// The active mask: MPPI_GPU_OPT if set, else the last setGpuOptimizations() value (default 0).
inline unsigned gpuOptimizations()
{
  int env = 0;
  return detail::envInt("MPPI_GPU_OPT", env) ? static_cast<unsigned>(env) : detail::gpuOptimizationMask();
}

/// Number of time chunks of kTimePipeline (MPPI_TCHUNKS if set), at least 1.
inline int gpuOptimizationTimeChunks()
{
  int env = 0;
  const int chunks = detail::envInt("MPPI_TCHUNKS", env) ? env : detail::gpuOptimizationTimeChunks();
  return chunks < 1 ? 1 : chunks;
}
}  // namespace kernels
}  // namespace mppi
