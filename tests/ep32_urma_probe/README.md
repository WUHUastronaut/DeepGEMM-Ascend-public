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
