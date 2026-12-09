#pragma once

#include <mppi/utils/gpu_err_chk.cuh>
#include <algorithm>
#include <utility>
#include <vector>

namespace mppi
{
namespace kernels
{
/** Exclusive workspace for one controller. Host access must be serialized by its owner.
 * reserve() orders outstanding work before growth or stream rebinding. Each instance owns
 * its CUDA device resources; destruction is nonthrowing and waits for both streams.
 */
struct RolloutDispatch
{
  unsigned requested = 0;
  unsigned effective = 0;
  const char* dynamics = "uninitialized";
  const char* fallback = "none";
  int chunks = 0;
};

struct FlatCostScratch
{
  RolloutDispatch dispatch;
  float* step_cost_d = nullptr;
  int* step_status_d = nullptr;
  float* terminal_cost_d = nullptr;
  float* state_d = nullptr;
  float* compact_d = nullptr;
  int output_words = 0;
  size_t steps = 0;
  int rollouts = 0;
  int state_words = 0;
  int device = -1;
  cudaStream_t owner_stream = nullptr;
  cudaStream_t dynamics_stream = nullptr;
  cudaEvent_t start_event = nullptr;
  std::vector<cudaEvent_t> chunk_events;

  FlatCostScratch() = default;
  FlatCostScratch(const FlatCostScratch&) = delete;
  FlatCostScratch& operator=(const FlatCostScratch&) = delete;
  ~FlatCostScratch() noexcept
  {
    reset();
  }

  void reset() noexcept
  {
    if (device < 0)
      return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess)
      return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess)
      return;
    cudaStreamSynchronize(owner_stream);
    if (dynamics_stream)
      cudaStreamSynchronize(dynamics_stream);
    cudaFree(step_cost_d);
    cudaFree(step_status_d);
    cudaFree(terminal_cost_d);
    cudaFree(state_d);
    cudaFree(compact_d);
    for (auto event : chunk_events)
      cudaEventDestroy(event);
    if (start_event)
      cudaEventDestroy(start_event);
    if (dynamics_stream)
      cudaStreamDestroy(dynamics_stream);
    step_cost_d = terminal_cost_d = state_d = nullptr;
    step_status_d = nullptr;
    compact_d = nullptr;
    output_words = 0;
    steps = 0;
    rollouts = state_words = 0;
    chunk_events.clear();
    dynamics_stream = nullptr;
    start_event = nullptr;
    device = -1;
    if (previous >= 0)
      cudaSetDevice(previous);
  }

  void swap(FlatCostScratch& other) noexcept
  {
    using std::swap;
    swap(step_cost_d, other.step_cost_d);
    swap(step_status_d, other.step_status_d);
    swap(terminal_cost_d, other.terminal_cost_d);
    swap(state_d, other.state_d);
    swap(compact_d, other.compact_d);
    swap(output_words, other.output_words);
    swap(steps, other.steps);
    swap(rollouts, other.rollouts);
    swap(state_words, other.state_words);
    swap(device, other.device);
    swap(owner_stream, other.owner_stream);
    swap(dynamics_stream, other.dynamics_stream);
    swap(start_event, other.start_event);
    swap(chunk_events, other.chunk_events);
  }

  void reserve(int count, int horizon, int state_dim, int chunks, cudaStream_t stream, int compact_words = 0)
  {
    if (count <= 0 || horizon <= 0 || state_dim < 0 || chunks < 0 || compact_words < 0)
      throw std::invalid_argument("Invalid rollout workspace dimensions");
    int current = -1;
    HANDLE_ERROR(cudaGetDevice(&current));
    if (device >= 0 && current != device)
      throw std::invalid_argument("Rollout workspace belongs to another CUDA device");
    const size_t total = static_cast<size_t>(count) * horizon;
    if (total <= steps && count <= rollouts && state_dim <= state_words && compact_words <= output_words &&
        chunks <= static_cast<int>(chunk_events.size()))
    {
      if (owner_stream != stream)
      {
        HANDLE_ERROR(cudaStreamSynchronize(owner_stream));
        if (dynamics_stream)
          HANDLE_ERROR(cudaStreamSynchronize(dynamics_stream));
        owner_stream = stream;
      }
      return;
    }
    // Allocate first. On any exception the temporary releases all successful allocations;
    // the current workspace stays valid, including its outstanding work.
    FlatCostScratch next;
    next.device = current;
    next.owner_stream = stream;
    next.steps = std::max(total, steps);
    next.rollouts = std::max(count, rollouts);
    next.state_words = std::max(state_dim, state_words);
    next.output_words = std::max(compact_words, output_words);
    HANDLE_ERROR(cudaMalloc(&next.step_cost_d, sizeof(float) * next.steps));
    HANDLE_ERROR(cudaMalloc(&next.step_status_d, sizeof(int) * next.steps));
    HANDLE_ERROR(cudaMalloc(&next.terminal_cost_d, sizeof(float) * next.rollouts));
    if (next.output_words)
      HANDLE_ERROR(cudaMalloc(&next.compact_d, sizeof(float) * next.output_words * next.steps));
    if (next.state_words)
      HANDLE_ERROR(cudaMalloc(&next.state_d, sizeof(float) * next.state_words * next.rollouts));
    chunks = std::max(chunks, static_cast<int>(chunk_events.size()));
    if (chunks)
    {
      int least = 0, greatest = 0;
      HANDLE_ERROR(cudaDeviceGetStreamPriorityRange(&least, &greatest));
      HANDLE_ERROR(cudaStreamCreateWithPriority(&next.dynamics_stream, cudaStreamNonBlocking, greatest));
      HANDLE_ERROR(cudaEventCreateWithFlags(&next.start_event, cudaEventDisableTiming));
      next.chunk_events.resize(chunks, nullptr);
      for (auto& event : next.chunk_events)
        HANDLE_ERROR(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    swap(next);
  }
};
}  // namespace kernels
}  // namespace mppi
