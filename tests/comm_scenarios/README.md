# Native communication scenarios

Construct expert/peer traffic, packed messages, grouped schedules and staged
arrivals independently of the transport. Execute supported workloads through
DeepGEMM's `SymmBuffer`, `urma::Jetty` and MTE primitives. No TileXR library,
headers, bootstrap, memory registration or queue implementation is needed.

For seven fixed functional checks on hardware, see
[最小功能测试说明](MINIMAL_FUNCTIONAL_TEST_CN.md).

## Inspect without hardware

From the repository root:

```bash
python tests/comm_scenarios/run.py --list --suite bandwidth
python tests/comm_scenarios/run.py --list --suite paced
python tests/comm_scenarios/run.py --plan --suite paced --bs 256 \
  --mode group32p_nodrain --pack 4 --pause-us 13 --wait-stages 1 --rank 0
python -m unittest discover -s tests/comm_scenarios -p 'test_*.py'
```

The plan contains byte-addressed copies and explicit wait, commit and drain
operations, plus source/receive route IDs for payload validation. Every receive
slot has one writer. As in the source workloads, the expert rank initiates both
directions: WRITE combines expert rows to token origins; READ dispatches token
rows from origins into expert rows. Preaggregation substitutes the host gateway
for the origin rank.

## Scenario coverage

| Suite | Workloads |
| --- | --- |
| `bandwidth` | FullMesh, CLOS and mixed; BS 256/512/1024; READ/WRITE; pack 1–4; commit every 4/8/16/32 WQEs |
| `controls` | CLOS peer versus expert-M-block/peer packing; direct versus node-gateway preaggregation; full BS/builder/pack/batch matrix |
| `grouped` | Direct 64P versus own-32P-group then other group; BS 32/64/128/256/512; pack 1–4 |
| `paced` | READ/WRITE; direct 64P, grouped with intermediate CQ drain, grouped without intermediate CQ drain; BS 32–1024; BF16/FP8+scale; pack 1–4; fixed arrivals and merged commits |
| `probe` | Native CTP READ/WRITE, SIMT/SIMD, 1–4 SGEs; normal and SQ/CQ wrap points; 2–64 ranks with 1–8 ranks per host |

Each rank has six experts; expert M-blocks contain up to 256 rows. Staged workloads
have `6 * ceil(BS / 256)` stages. Grouped pacing uses half the stages for each
32P group and requires BS >= 256. `--wait-stages N` commits after N+1 stages;
a partial group commits at the phase end. The intermediate-drain mode requires
N smaller than the half-stage count. Non-paced grouped runs commit every eight
tokens for pack=1 and sixteen for pack>1.

`--list` lists the suite matrix; selectors such as `--bs`, `--pack`, `--mode`,
`--builder` filter it. `--pause-us` and `--wait-stages` override the selected
paced cases and accept multiple values. `--jetties` and `--sge-layout` also accept
multiple values and expand selected cases. `--run` executes one case, or the
filtered suite with `--matrix`. Invalid waits past a grouped phase are excluded
from the matrix; a single invalid case is rejected.
The default one-case selection uses single-SGE WRITE, BS=256 and pack=1.

The EP64 matrices contain 864 bandwidth, 1152 controls, 80 grouped, 2256 paced
and 56 probe cases before optional allocation/layout overrides. Paced matrices
include READ/WRITE, pack 1–4 and wait 0–3 where valid. Their default builder is
`single`, matching the source; `--builder simt` or `simd` also works with the
matrix. The controls matrix includes every BS, builder and batch combination
from the original CLOS controls.

List a combined READ sweep without hardware:

```bash
python tests/comm_scenarios/run.py --list --suite paced --bs 256 \
  --direction read --pack 4 --mode group32p --builder simt \
  --jetties 8:4 12:4 48_16 --pause-us 0 10 13 --wait-stages 0 1 2 \
  --sge-layout contiguous discrete --read-working-set-mib 0 128
```

## Native capability mapping

- Same-host workload traffic uses MTE; cross-host READ and WRITE use native
  `urma::Jetty`. Probe mode forces CTP even for a same-host edge.
- `--builder single` packs contiguous rows into one SGE. `simt` and `simd`
  assemble 1–4 SGEs through their respective execution units. `--sge-layout auto`
  uses contiguous rows in normal workloads and discrete rows in probes, as in
  TileXR. Explicit `contiguous` and `discrete` work in either family. Discrete
  local rows have guard rows between segments; the remote range is contiguous. Every
  payload word and guard row is checked after retirement. READ scatters into
  local rows; WRITE gathers from local rows.
- `--jetties native` uses the existing rank-staggered `combine_lane` policy.
  Explicit `48_16`, `24_24`, `16_16`, `16_8`, `8_8`, `16_0`, or `SIX:TWO` select the counts of
  active six-port/two-port SQ owners, plus seven MTE-only owners. Each network
  owner has a distinct native channel. Endpoint creation, registration and
  connection remain in `UrmaChannels`. It must also create peer channels, so
  physical channel counts can exceed active owner counts; both counts are
  reported rather than treating them as equal.
  Custom allocations require SIX > 0, TWO >= 0 and SIX+TWO <= 64; the old
  bandwidth default `8:4` and configurations such as `12:4` are supported.
- Per-peer traffic chooses six/two in a rank-staggered 3:1 sequence, then rotates
  among that endpoint's owners; `16_0` sends all CLOS traffic through six-port.
  This separates traffic ratio from SQ allocation ratio.
- `rank_hosts` supplies host identity. Benchmark workloads require eight
  consecutive ranks per host. Probe workloads use `--local-world` (default 8),
  allowing two-card, two-host and intermediate topologies. CLOS's native backend
  requires 1/2/4/8 ranks per host; other CLOS plans are marked unsupported.
  Test channels have a separate lifetime and name from fused MegaMoE channels,
  so changing test configurations does not reuse an incompatible pooled table.
  POD `union_port_ids` remains the fused model's physical-topology input; it is
  not a jetty count parameter.
- `--suite probe --probe wrap` first advances CQ to its penultimate position,
  aligns SQ with ordinary NOPs, then issues a checkpoint. The data WQE starts
  at the last SQ BB and its completion crosses the CQ owner phase. The trace
  records `[sq_depth, cq_depth, initial_head, initial_completed, wrap_head,
  wrap_completed, final_head, final_completed, sq_tail, cq_tail]` per owner.
  Only actual CTP owners emit queue positions. Padding is included in probe
  timing, so wrap probes are correctness tests, not bandwidth comparisons.
- Owners execute independent streams. MTE retires its scratch before reuse.
  This preserves workload semantics without reproducing the old kernel's
  instruction sequence or its performance.
- Preaggregation is a traffic-placement control. It maps destinations to a host
  gateway; it does not time a packing/reduction operator.
- READ benchmark matrices default to the original 128 MiB minimum source
  working set. The planner allocates symmetric source/receive slots until the
  smallest rank's source bytes exceed that target; round i uses slot i modulo
  the slot count. Sources are initialized once before all rounds, and receive
  rows are cleared before each reuse. `--read-working-set-mib 0` selects one
  slot, and `0 128` compares both constructions. Single cases and probes default
  to one slot. Results record `source_slots` and `read_source_bytes`; short runs
  may visit only part of the allocated working set and do not prove a cold cache.

The private COPY operation's last word is 0 for packed single-SGE, +N for N
discrete SGEs and -N for N contiguous SGEs. Both native builders and MTE decode
the same count and local stride. This is a test-table contract, not a public
communication API.

Probe only two selected cards on one host:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  tests/comm_scenarios/run.py --run --suite probe --world 2 --local-world 2 \
  --plane fullmesh_only --direction write --builder simt --pack 4
```

For a two-host probe with one rank per host, use the normal multi-host torchrun
arguments with `--nnodes=2 --nproc-per-node=1`, and select
`--suite probe --world 2 --local-world 1 --plane clos_only`. Peer and device
selection remain torchrun/HCCL responsibilities.

Old physical SQ-depth overrides and raw WQE/CQE byte inspection are not copied
into scenario construction; queue allocation and completion checks use the
native backend. Old detailed performance-report formats are also not reproduced.

## Run on Ascend950

Build/install this checkout using the repository's normal `setup.py` procedure.
The private test launch binding is part of the extension and the device workload
is JIT compiled. Use the same CANN/driver stack as native MegaMoE URMA.

Single host, eight cards:

```bash
torchrun --standalone --nproc-per-node=8 tests/comm_scenarios/run.py \
  --run --world 8 --plane fullmesh_only --bs 256 --pack 4
```

On each of eight hosts, with the same rendezvous address and a distinct node rank:

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/comm_scenarios/run.py --run --suite paced --world 64 \
  --bs 256 --mode group32p_nodrain --pack 4 --pause-us 13 --wait-stages 1
```

Ten warmups precede ten measured rounds. Reuse native `ClockAlign` outside the
ACL event interval. One-slot cases seed a new epoch each round; rotating READ
cases initialize a distinct epoch per slot before all rounds. Every round waits
for transfers to complete and checks every received word before buffer reuse. Rank 0 appends
JSONL records with all rank times, plane bytes and per-rank bandwidth using the
slowest rank of each round. Invalid combinations fail before device initialization.

CPU tests establish traffic construction and schedule semantics only. Native
compilation and execution require the target toolchain and hardware; neither was
available on the migration host. Migration provenance and scope are recorded in
[the plan](../../docs/plans/2026-12-07-comm-scenarios.md).

Additional examples:

```bash
# Single-case configuration arguments for the torchrun commands above:
# Cross-host READ, SIMD SGL and explicit endpoint owner counts
# --run --direction read --builder simd --pack 4 --jetties 16_8
# Same-host CTP wrap probe
# --run --suite probe --world 8 --plane fullmesh_only --builder simt --pack 4 --probe wrap
```

## Compile without occupying an NPU

```bash
python tests/comm_scenarios/compile.py --sdk "$ASCEND_HOME_PATH" --output /tmp/comm-compile
```

This runs CPU tests and compiles eighteen world/direction/builder kernel
variants (world 2/8/64). Use `--worlds 2 4 8 16 32 64` to include other template
sizes. It never imports `torch_npu`, initializes a device, creates a
communicator, or launches a kernel. Native host-extension compilation is the
repository's normal `python setup.py build_ext` step and is separate from this
standalone device compile check.
