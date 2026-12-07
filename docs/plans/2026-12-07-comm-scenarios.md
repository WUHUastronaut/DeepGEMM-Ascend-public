# Communication scenario migration

Approved scope: migrate TileXR scenario construction, using DeepGEMM communication
and allocation facilities; do not import TileXR bootstrap, queue implementation,
registration, or resource management.

Sources: TileXR `eb1b5c1c`, `tools/urma_coalesce_bench/{host/plan.cpp,run.py,
run_grouped_32p.py,run_stage_merge.py,probe/run.py}`. Target base: `166248c`.

1. Add a CPU-only case/planner module under `tests/comm_scenarios`. Preserve
   uniform expert routes, peer grouping, preaggregation, pack boundaries,
   stage arrival and commit/drain boundaries. Keep unsupported cases explicit.
2. Add a small native test launch binding and JIT kernel, reusing
   `mega_moe::SymmBuffer`, `urma::Jetty`, and existing MTE copy primitives.
   No transport implementation changes. Existing Jetty supports WRITE only;
   discrete SGE, physical SQ-tail probes and custom jetty ratios remain unsupported.
3. Add a torchrun runner with payload checks, per-rank event timing, and existing
   ClockAlign. Provide CPU-only listing/planning without importing torch.
4. Validate planner ownership, route conservation, pack/stage boundaries and
   matrix coverage on CPU. Compile Python and inspect native ABI. Native compilation
   and hardware validation require CANN and Ascend950, absent on this host.

The original checkout is preserved; work occurs in the task-owned worktree.


## Authorized follow-up adaptation

The user requested all deferred adaptations after the initial migration:
READ, endpoint owner counts, multi-SGE builders and physical ring probes.
Extend native `urma::Jetty` for READ and variable-BB SGL descriptors, preserving
existing WRITE callers; extend `UrmaChannels` for explicit lane owner counts.
Keep test channel ownership separate from pooled production channels. Use
portable descriptor CPU tests, traffic/guard simulations and compile all device
variants. The green POD cluster is authorized for CPU and compile checks only;
do not initialize NPU devices, allocate device memory, initialize communication,
or launch kernels during that validation. Hardware transfer correctness remains
unverified until separately authorized device validation.

## Scenario coverage follow-up after PR #1

The user requested completion of the scenario construction after comparing merged
branch `526ad17` with TileXR `eb1b5c1c`. Reuse native communication and keep
production endpoint/registration/queue management unchanged.

1. Restore READ's expert initiator and the source/receive row contracts from
   TileXR `host/plan.cpp` and `host/main.cpp`.
2. Separate contiguous benchmark SGEs from discrete probe SGEs. Encode the layout
   in the private operation table and update only its test kernel decoder.
3. Complete controls and paced matrices; accept lists of stage pauses, merge
   spans and custom six/two owner allocations through the existing native API.
4. Construct 2..64-rank probes with 1..8 ranks per host. Keep native CLOS's
   power-of-two ranks-per-host restriction visible. Broaden the private launch
   rank guard for forced-CTP probes; do not modify production communication.
5. Add symmetric READ slot rotation exceeding a configurable source working
   set. Default benchmark matrices to the old 128 MiB target; minimal single
   cases keep one slot. Initialize sources before rounds and clear receive
   slots before reuse.
6. Validate the independent READ row oracle, complete transfer/guard simulation,
   matrix selections, custom owner counts, topology and rotated slot bounds.
   Run portable descriptor tests and Python checks. Local CANN/Ascend hardware
   is absent, so native compilation and device transfer remain unverified for
   the follow-up; PR #1's seven passes apply to its earlier code only.

Update the existing runner README, minimal commands and validation record with
these contracts. Old raw WQE/CQE inspection, physical queue-depth overrides and
performance-report formats are outside this scenario-construction follow-up.
