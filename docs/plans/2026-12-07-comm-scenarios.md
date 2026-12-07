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
