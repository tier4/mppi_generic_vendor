#include <gtest/gtest.h>
#include <mppi/core/mppi_common.cuh>
#include <cstring>
#include <vector>

namespace
{
struct Stream
{
  cudaStream_t value = nullptr;
  Stream() { HANDLE_ERROR(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamSynchronize(value); cudaStreamDestroy(value); }
};

__global__ void fillSteps(float* cost, int* status, float* terminal, int count, int horizon, float value)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count * horizon) { cost[i] = value; status[i] = 0; }
  if (i < count) terminal[i] = value * horizon;
}

class RolloutWorkspace : public ::testing::Test
{
  void SetUp() override
  {
    int count = 0;
    const auto error = cudaGetDeviceCount(&count);
    if (error == cudaErrorNoDevice || (error == cudaSuccess && count == 0)) GTEST_SKIP();
    ASSERT_EQ(error, cudaSuccess);
  }
};

TEST_F(RolloutWorkspace, IndependentStreamsAndCapacityChanges)
{
  Stream first, second;
  mppi::kernels::FlatCostScratch a, b;
  for (const int horizon : {1, 2, 3, 16, 32, 64, 80, 128, 7})
  {
    constexpr int count = 65;
    a.reserve(count, horizon, 27, 4, first.value, 11);
    b.reserve(count, horizon, 27, 4, second.value, 11);
    ASSERT_NE(a.step_cost_d, b.step_cost_d);
    ASSERT_NE(a.state_d, b.state_d);
    ASSERT_NE(a.compact_d, b.compact_d);
    // Both submissions remain outstanding together; terminal storage becomes the reduced result
    // only after each block has consumed its own terminal value.
    fillSteps<<<(count * horizon + 127) / 128, 128, 0, first.value>>>(
      a.step_cost_d, a.step_status_d, a.terminal_cost_d, count, horizon, 2.0F);
    fillSteps<<<(count * horizon + 127) / 128, 128, 0, second.value>>>(
      b.step_cost_d, b.step_status_d, b.terminal_cost_d, count, horizon, 3.0F);
    mppi::kernels::rolloutCostFlatReduceKernel<<<count, horizon, horizon * sizeof(float), first.value>>>(
      horizon, count, a.step_cost_d, a.step_status_d, a.terminal_cost_d, a.compact_d, nullptr);
    mppi::kernels::rolloutCostFlatReduceKernel<<<count, horizon, horizon * sizeof(float), second.value>>>(
      horizon, count, b.step_cost_d, b.step_status_d, b.terminal_cost_d, b.compact_d, nullptr);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaStreamSynchronize(first.value));
    HANDLE_ERROR(cudaStreamSynchronize(second.value));
    std::vector<float> values(count);
    HANDLE_ERROR(cudaMemcpy(values.data(), a.compact_d, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : values) EXPECT_EQ(value, 4.0F);
    HANDLE_ERROR(cudaMemcpy(values.data(), b.compact_d, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : values) EXPECT_EQ(value, 6.0F);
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

TEST_F(RolloutWorkspace, RejectsWrongDeviceAndRestoresDeviceOnCleanup)
{
  int count = 0, original = 0;
  HANDLE_ERROR(cudaGetDeviceCount(&count));
  if (count < 2) GTEST_SKIP() << "Two CUDA devices required";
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
