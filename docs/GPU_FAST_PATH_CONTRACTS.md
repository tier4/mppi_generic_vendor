# GPU fast-path contracts

The optimization mask requests implementations; it does not prove which ones executed.
`VanillaMPPIController::getRolloutDispatch()`, `usedStagedWeights()` and the colored sampler's
`getEffectiveGpuOptimizations()` describe the last execution. Query them after completion.
The process-wide mask must only change with exclusive access and no MPPI work in flight.
`ScopedGpuOptimizations` restores the prior mask on exceptions.

## Ownership and compatibility

Each controller owns its flat-cost workspace. The workspace owns its device allocations,
continuation state, compact outputs, side stream and events. It is noncopyable. Independent
controllers have independent storage. Calls on one controller still require serialized host
access. Growth and stream rebinding wait for previous consumers; changing CUDA devices requires
a separate workspace. Cleanup selects the owning device, drains both streams, releases resources
without throwing, and restores the previously selected device.

Vanilla controllers allocate supported workspaces during initialization. Callers of the standalone
split launcher may provide their own workspace; omitting it selects the reference cost path.
`FlatCostCompatibility<Cost, Sampler>` defaults to false. Opt in only when initialization and
cost evaluation support independent timesteps with no dependency on the original block mapping
or running-cost side effects in terminal evaluation.

`PipelineCompatibility<Dynamics, Cost, Sampler>` additionally certifies the precise shared compact
layout and supplies a preflight check for every four-aligned chunk. A rejected preflight selects
reference execution before any samples are modified. Refusing a launch after successful preflight
is a contract violation. Public trajectory storage always retains the full output layout:
private compact storage is expanded after the last chunk. Sampled/top trajectory readers therefore
retain their existing strides. Expansion adds memory traffic and must be included in benchmarks.

Fast launch feasibility uses the current device and actual kernel attributes, including static
plus dynamic shared memory, thread limits and occupancy. Metadata is cached; unsupported staged
weighting or flat/pipeline launches fall back. No GPU device reset is supported while controllers
or their CUDA resources are alive.

## Sampler arithmetic

Fused colored noise is disabled unless the embedding build defines
`MPPI_FUSED_NOISE_PRECISE_MATH=1`. This certifies default FMA contraction, precise division and
preserved subnormals for the translation unit. Do not define it with `--fmad=false`, approximate
division, flush-to-zero or fast math. Those builds use the reference two-pass implementation.
The planning integration derives this definition from its configured flags, including NVCC's
prepend/append environment flags. Reconfigure when flags change.

## Timing

Nonpipeline split rollouts retain `MPPI/rollout_dynamics` and `MPPI/rollout_cost`.
Pipelined rollouts use these phases:

- `MPPI/rollout_pipeline`: inclusive elapsed time on the main stream, including dependency waits.
- `MPPI/rollout_dynamics_chunk`: actual dynamics on the side stream, aggregated across chunks.
- `MPPI/rollout_cost_chunk`: actual stage/terminal cost on the main stream after its dependency wait.
- `MPPI/rollout_output_expansion`: reconstruction of the public full outputs.
- `MPPI/rollout_cost_reduction`: final costs and safety-status reduction.

Do not sum overlapping chunk times or add nested phases to inclusive elapsed time. Reserve at
least 16 GPU event pairs per iteration plus upload/map overhead in an embedding recorder.

## Validation status

These fixes were reviewed statically. No build, test, sanitizer or benchmark was run by the agent.
Added cases cover independent stream workspaces, growth/rebinding/cleanup, device mismatch,
resource limits, power-of-two and odd reductions, safety-status merging, analytic raw flat costs,
dense terminal costs, weighting statistics and colored-noise samples. The planning tests cover
forced split dispatch and full/compact register outputs with partial blocks, short horizons,
delays and hold/restart state. Run the suites with C++17, then GPU memory/race/synchronization
checks. Repeat the sampler suite with supported default math and with the certification disabled
under alternative math flags. Unsupported fast-path hardware must demonstrate fallback; use a
supported GPU for tests that explicitly require a named rollout implementation.

Two full controllers with different inputs, asynchronous overlap, lifecycle stress, real
multi-device execution and target-hardware latency remain owner-run integration validation.
Historical performance results do not measure this repaired revision.
