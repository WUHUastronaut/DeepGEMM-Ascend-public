# EP32 URMA destination and lane comparison

This probe checks whether URMA has the local-card 0/4 latency split observed
in the [EP32 MEM probe](../ep32_mem_probe/VALIDATION.md). It joins 32 ranks on
four 8-card hosts. Rank 0 sends 12 rows of 5120 bytes to one target at a time;
all ranks participate in TileXR alignment and receive-buffer verification.

Targets 8/12, 16/20 and 24/28 compare local cards 0/4 on three receiving hosts.
Each target is measured with worker 0 (lane 1, 2-port endpoint) and worker 1
(lane 0, 6-port endpoint), in separate rounds. The probe uses the existing EP32
URMA endpoint selection, complete endpoint bootstrap and channel table.
It allocates 32 SQ owners per lane, with one active sending worker per round.

The transfer helper is the EP16 WRITE path parameterized for 32 peer entries:
two staged WQE buffers, batches of 8 and 4 WRITEs, two doorbells and two CQ
completions. There is no Jetty state cache. INIT, WQE construction, SQ copies,
doorbells and CQ waiting are included in the kernel interval. The diagnostic
`SymmBuffer._urma_channel_ptr` borrows the prepared table; keep the arena alive
until all launches complete.

Each of 12 cases has 2 warmups, 5 measurements and 1 profile (96 rounds per rank).
TileXR 0.3.0 calibrates every round and releases the business stream against a
common reference, with a 200 ms lead. Its endpoint follows MASTER_ADDR at port
49754 and domain 100 (actual port 49854). A missing completion marker, missed
deadline or payload mismatch rejects the round. This is a matched destination
diagnostic, not a 32-sender throughput or full hybrid-send benchmark.

Build a private native extension from this revision to expose the prepared
channel table, then compile CPU artifacts after sourcing the matching CANN SDK:

```bash
python3 setup.py build_ext --inplace
bash tests/ep32_urma_probe/compile.sh /dev/shm/ep32-urma-artifacts
```

Launch all four hosts with their distinct NODE_RANK, matching artifacts and an
isolated result directory after confirming a stable idle window:

```bash
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr=7.248.102.57 --master-port=49592 \
  tests/ep32_urma_probe/runner.py --artifacts /dev/shm/ep32-urma-artifacts \
  --output /dev/shm/ep32-urma-results
```

A CPU TCPStore at MASTER_PORT + 1 waits for all 32 devices to initialize before
creating HCCL communication state. Device initialization that
lasts over 45 seconds emits one Python stack dump; no signal observer or preload
library is installed. Startup waiting has a 150-second timeout.

Retain per-rank manifests, rounds, shutdown checkpoints and each case's Perfetto
trace. Compare target-card latency within the same lane; changing worker and
lane together does not isolate the hardware effect of lane width.

The runner also accepts `--world 16`, explicit `--peers` and
`--clock-endpoint` / `--clock-domain` for direction and machine comparisons.
Build each world in its own artifact directory:

```bash
bash tests/ep32_urma_probe/compile.sh /dev/shm/urma16-artifacts 16
bash tests/ep32_urma_probe/compile.sh /dev/shm/urma32-artifacts 32
```

The artifact manifest's world must match the process group. For example, with
16 ranks, `--peers 8 9 10 11 12 13 14 15` checks every card of the receiving
host. Rank 0 remains the sole sender; reversing the ordered host list reverses
the physical direction while preserving its logical role and kernel workload.

EP16 uses the existing single-endpoint URMA backend (first UBC_CTP link), worker
0 and lane 0. Its endpoint is not labelled as a 6-port or 2-port lane because
this backend does not select by bandwidth coefficient. EP32 retains the two
bandwidth-selected endpoint lanes and workers 0/1. Compare cards within the
same world, lane and software environment.

Both world sizes send exactly 12 rows / 60 KiB. For EP16 this selects the first
12 of a peer's 24 BS64/TopK6 route rows, matching the MEM diagnostic rather than
measuring its complete all-to-all route. Source-row calculation and receive
slots are checked by CPU tests; all ranks verify received bytes at runtime.

Receiver expectations must use the selected world's route plan, not the default
32-rank `tokens(peer)` helper. During EP16 adaptation this mismatch falsely
rejected the payload: rank 8's second row is token 4 at world 16, but token 6
at world 32. The runner now consumes `plan.source_tokens_by_peer` directly;
CPU tests validate this plan against the independent BS64/TopK6 route and
check the 16/32 distinction. Failed rounds also retain a bounded synthetic
payload mismatch report before cleanup. Earlier failed runs remain NOT_PASS;
new hardware validation is required before reporting URMA latency.
