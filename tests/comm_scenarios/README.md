# Native communication scenarios

Construct expert/peer traffic, packed messages, grouped schedules and staged
arrivals independently of the transport. Execute supported workloads through
DeepGEMM's `SymmBuffer`, `urma::Jetty` and MTE primitives. No TileXR library,
headers, bootstrap, memory registration or queue implementation is needed.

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
slot has one writer. READ plans pull from the source into the destination.

## Scenario coverage

| Suite | Workloads |
| --- | --- |
| `bandwidth` | FullMesh, CLOS and mixed; BS 256/512/1024; READ/WRITE; pack 1–4; commit every 4/8/16/32 WQEs |
| `controls` | CLOS peer versus expert-M-block/peer packing; direct versus node-gateway preaggregation |
| `grouped` | Direct 64P versus own-32P-group then other group; BS 32/64/128/256/512; pack 1–4 |
| `paced` | Direct 64P, grouped with intermediate CQ drain, grouped without intermediate CQ drain; BS 32–1024; BF16/FP8+scale; fixed arrival spacing and merged commits |
| `probe` | Catalog of READ/WRITE, SIMT/SIMD and 1–4 SGE normal/wrap points; not executable with the current native API |

Each rank has six experts; expert M-blocks contain up to 256 rows. Staged workloads
have `6 * ceil(BS / 256)` stages. Grouped pacing uses half the stages for each
32P group and requires BS >= 256. `--wait-stages N` commits after N+1 stages;
a partial group commits at the phase end. The intermediate-drain mode requires
N smaller than the half-stage count. Non-paced grouped runs commit every eight
tokens for pack=1 and sixteen for pack>1.

`--list` lists the suite matrix; selectors such as `--bs`, `--pack`, `--mode`,
`--builder` filter it. `--pause-us` and `--wait-stages` override the selected
paced cases. `--run` executes one case, or the filtered suite with `--matrix`.
The default one-case selection uses single-SGE WRITE, BS=256 and pack=1.

## Native capability mapping

- Same-host traffic uses native MTE, including READ. Cross-host WRITE uses the
  existing URMA Jetty. Cross-host READ is explicitly unsupported.
- Packs are contiguous byte ranges in one native SGE. SIMT/SIMD multi-SGE WQE
  builders, discrete-SGE validation and controlled physical SQ-tail probes are
  catalogued as unsupported; they do not silently become single-SGE tests.
- The native EP64 channel setup selects both six-port and two-port endpoints.
  `combine_lane(core, rank, 64)` selects two-port for `core % 4 == rank % 4`,
  otherwise six-port: 24/8 owners, staggered by rank. Reuse this policy without
  copying TileXR's channel allocation. Old `--jetties 48_16`, `24_24`, `16_16`,
  `16_8`, `8_8`, `16_0` are recognized but explicitly unsupported.
- Native `prepare_combine_urma(rank_hosts)` supplies host identity. These workloads
  require eight consecutive process-group ranks per host. POD `union_port_ids`
  describes physical topology for fused MegaMoE scheduling; it is not a jetty
  count parameter. The test's 32P ordering is constructed directly in its plan.
- Each of the 32 native owners executes one operation stream. MTE retires copies
  before reusing its scratch. Commit batching applies to URMA. This preserves
  traffic and schedule intent; it does not reproduce TileXR's multi-jetty kernel
  instruction sequence, queue count or performance.
- Preaggregation is a traffic-placement control. It maps destinations to a host
  gateway; it does not time a packing/reduction operator.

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
ACL event interval. Every round seeds a new epoch, waits for all senders to
complete, then checks every received word before buffer reuse. Rank 0 appends
JSONL records with all rank times, plane bytes and per-rank bandwidth using the
slowest rank of each round. Unsupported matrix entries are recorded as
`unsupported`, never `passed`; explicitly running an unsupported case fails.

CPU tests establish traffic construction and schedule semantics only. Native
compilation and execution require the target toolchain and hardware; neither was
available on the migration host. Migration provenance and scope are recorded in
[the plan](../../docs/plans/2026-12-07-comm-scenarios.md).
