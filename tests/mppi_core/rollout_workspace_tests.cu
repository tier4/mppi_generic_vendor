#include <gtest/gtest.h>
#include <mppi/core/mppi_common.cuh>
#include <mppi/cost_functions/cartpole/cartpole_quadratic_cost.cuh>
#include <mppi/sampling_distributions/gaussian/gaussian.cuh>
#include <cstring>
#include <vector>

namespace
{
struct Stream
{
  cudaStream_t value = nullptr;
  Stream()
  {
    HANDLE_ERROR(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking));
  }
  ~Stream()
  {
    cudaStreamSynchronize(value);
    cudaStreamDestroy(value);
  }
};

__global__ void fillSteps(float* cost, int* status, float* terminal, int count, int horizon, float value)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count * horizon)
  {
    cost[i] = value;
    status[i] = mppi::safety::event(1 + i % 3, i % horizon, i % 11);
  }
  if (i < count)
    terminal[i] = value * horizon;
}

class RolloutWorkspace : public ::testing::Test
{
  void SetUp() override
  {
    int count = 0;
    const auto error = cudaGetDeviceCount(&count);
    if (error == cudaErrorNoDevice || (error == cudaSuccess && count == 0))
      GTEST_SKIP();
    ASSERT_EQ(error, cudaSuccess);
  }
};

TEST_F(RolloutWorkspace, IndependentStreamsAndCapacityChanges)
{
  Stream first, second;
  mppi::kernels::FlatCostScratch a, b;
  for (const int horizon : { 1, 2, 3, 16, 32, 64, 80, 128, 7 })
  {
    constexpr int count = 65;
    a.reserve(count, horizon, 27, 4, first.value, 11);
    b.reserve(count, horizon, 27, 4, second.value, 11);
    ASSERT_NE(a.step_cost_d, b.step_cost_d);
    ASSERT_NE(a.state_d, b.state_d);
    ASSERT_NE(a.compact_d, b.compact_d);
    // Both submissions remain outstanding together, with distinct cost and status buffers.
    fillSteps<<<(count * horizon + 127) / 128, 128, 0, first.value>>>(a.step_cost_d, a.step_status_d, a.terminal_cost_d,
                                                                      count, horizon, 2.0F);
    fillSteps<<<(count * horizon + 127) / 128, 128, 0, second.value>>>(b.step_cost_d, b.step_status_d,
                                                                       b.terminal_cost_d, count, horizon, 3.0F);
    mppi::kernels::rolloutCostFlatReduceKernel<<<count, horizon, horizon * sizeof(float), first.value>>>(
        horizon, count, a.step_cost_d, a.step_status_d, a.terminal_cost_d, a.compact_d,
        reinterpret_cast<int*>(a.state_d));
    mppi::kernels::rolloutCostFlatReduceKernel<<<count, horizon, horizon * sizeof(float), second.value>>>(
        horizon, count, b.step_cost_d, b.step_status_d, b.terminal_cost_d, b.compact_d,
        reinterpret_cast<int*>(b.state_d));
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaStreamSynchronize(first.value));
    HANDLE_ERROR(cudaStreamSynchronize(second.value));
    std::vector<float> values(count);
    HANDLE_ERROR(cudaMemcpy(values.data(), a.compact_d, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : values)
      EXPECT_EQ(value, 4.0F);
    HANDLE_ERROR(cudaMemcpy(values.data(), b.compact_d, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : values)
      EXPECT_EQ(value, 6.0F);
    std::vector<int> status(count);
    HANDLE_ERROR(cudaMemcpy(status.data(), a.state_d, count * sizeof(int), cudaMemcpyDeviceToHost));
    for (int r = 0; r < count; ++r)
    {
      int expected = 0;
      for (int t = 0; t < horizon; ++t)
      {
        const int i = r * horizon + t;
        expected = mppi::safety::merge(expected, mppi::safety::event(1 + i % 3, t, i % 11));
      }
      EXPECT_EQ(status[r], expected);
    }
  }
  a.reserve(65, 7, 27, 4, second.value, 11);
  EXPECT_EQ(a.owner_stream, second.value);
  a.reset();
  a.reset();
  EXPECT_EQ(a.device, -1);
  EXPECT_EQ(a.step_cost_d, nullptr);
  a.reserve(1, 1, 1, 1, first.value, 1);
  EXPECT_NE(a.step_cost_d, nullptr);
}

TEST_F(RolloutWorkspace, FlatIntermediateCostsAndDenseTerminalMatchReference)
{
  using Sampler = mppi::sampling_distributions::GaussianDistribution<CartpoleDynamicsParams>;
  constexpr int count = 17, horizon = 32;
  CartpoleQuadraticCost cost;
  auto params = cost.getParams();
  for (float& value : params.desired_terminal_state)
    value = 0.0F;
  params.cart_position_coeff = 1.0F;
  params.terminal_cost_coeff = 2.0F;
  cost.setParams(params);
  cost.GPUSetup();
  Sampler sampler(typename Sampler::SAMPLING_PARAMS_T(count, horizon, 1));
  sampler.GPUSetup();
  std::vector<float> means(horizon, 0.0F), controls(count * horizon, 0.0F);
  sampler.copyImportanceSamplerToDevice(means.data(), 0, true);
  HANDLE_ERROR(cudaMemcpy(sampler.getControlSample(0, 0, 0), controls.data(), controls.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
  mppi::kernels::FlatCostScratch buffers;
  buffers.reserve(count, horizon, 0, 0, nullptr, 4);
  std::vector<float> outputs(count * horizon * 4, 0.0F);
  for (int i = 0; i < count * horizon; ++i)
    outputs[4 * i] = (i % 13 - 6) * 0.125F;
  HANDLE_ERROR(cudaMemcpy(buffers.compact_d, outputs.data(), outputs.size() * sizeof(float), cudaMemcpyHostToDevice));
  dim3 block(128, 1, 1);
  const auto shared = mppi::kernels::calcRolloutCostKernelSharedMemSize(&cost, &sampler, block);
  ASSERT_TRUE(mppi::kernels::supportsKernelLaunch(
      mppi::kernels::rolloutCostFlatKernel<CartpoleQuadraticCost, Sampler, false>, 128, shared));
  for (bool dense : { false, true })
  {
    const int threads = count * horizon + (dense ? count : 0);
    mppi::kernels::rolloutCostFlatKernel<CartpoleQuadraticCost, Sampler, false>
        <<<(threads + 127) / 128, block, shared>>>(cost.cost_d_, sampler.sampling_d_, 0.1F, horizon, count, 0.0F, 0.0F,
                                                   buffers.compact_d, buffers.step_cost_d, buffers.step_status_d,
                                                   buffers.terminal_cost_d, 0, horizon, dense);
    HANDLE_ERROR(cudaGetLastError());
    std::vector<float> steps(count * horizon), terminal(count);
    std::vector<int> status(count * horizon);
    HANDLE_ERROR(cudaMemcpy(steps.data(), buffers.step_cost_d, steps.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HANDLE_ERROR(
        cudaMemcpy(terminal.data(), buffers.terminal_cost_d, terminal.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HANDLE_ERROR(cudaMemcpy(status.data(), buffers.step_status_d, status.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count * horizon; ++i)
    {
      EXPECT_EQ(steps[i], outputs[4 * i] * outputs[4 * i]);
      EXPECT_EQ(status[i], 0);
    }
    for (int r = 0; r < count; ++r)
    {
      const float last = outputs[4 * ((r + 1) * horizon - 1)];
      EXPECT_EQ(terminal[r], 2.0F * last * last);
    }
  }
}

TEST_F(RolloutWorkspace, RejectsWrongDeviceAndRestoresDeviceOnCleanup)
{
  int count = 0, original = 0;
  HANDLE_ERROR(cudaGetDeviceCount(&count));
  if (count < 2)
    GTEST_SKIP() << "Two CUDA devices required";
  HANDLE_ERROR(cudaGetDevice(&original));
  mppi::kernels::FlatCostScratch a;
  a.reserve(2, 3, 1, 1, nullptr);
  const int other = (original + 1) % count;
  HANDLE_ERROR(cudaSetDevice(other));
  EXPECT_THROW(a.reserve(2, 3, 1, 1, nullptr), std::invalid_argument);
  a.reset();
  int current = -1;
  HANDLE_ERROR(cudaGetDevice(&current));
  EXPECT_EQ(current, other);
  HANDLE_ERROR(cudaSetDevice(original));
}

TEST_F(RolloutWorkspace, LaunchSupportRejectsImpossibleResources)
{
  int device = 0;
  HANDLE_ERROR(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  HANDLE_ERROR(cudaGetDeviceProperties(&prop, device));
  EXPECT_TRUE(mppi::kernels::supportsKernelLaunch(fillSteps, 128, 0));
  EXPECT_FALSE(mppi::kernels::supportsKernelLaunch(fillSteps, prop.maxThreadsPerBlock + 1, 0));
  EXPECT_FALSE(mppi::kernels::supportsKernelLaunch(fillSteps, 128,
                                                   std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin) + 1));
}
}  // namespace
