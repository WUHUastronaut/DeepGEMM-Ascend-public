# EP32 MEM destination comparison

This experiment joins 32 ranks on four 8-card hosts. It tests whether the
destination-dependent latency observed in the EP16 MEM probe persists at EP32.
It measures a single sender (rank 0), one active AIV worker, 12 rows of 5120 B,
using the same double-buffer MTE implementation and 60 KiB per destination as
the EP16 single-sender control. All 32 ranks participate in HCCL setup,
TileXR clock calibration, aligned release, and payload verification.

The [32-rank validation](VALIDATION.md) reproduced the local-card 0/4 latency
split on all three receiving hosts. This MEM-path behavior also occurs at EP32.
The [URMA comparison](../ep32_urma_probe/README.md) tests both EP32 URMA lanes
against the same destinations and payload size.

Targets 8/12, 16/20 and 24/28 compare local cards 0/4 on all three receiving hosts.
BS64/TopK6 route inversion uses world size 32; its 12 rows per peer are checked
against the complete token routing. This is a destination-latency diagnostic,
not the bandwidth of 32 simultaneously active senders or an EP32 URMA test.

The source HCCL mapping and extension are the tested DeepGEMM revision
45eeffdc144a182250ca12b277b474cebe62fed2. The MEM helper accepts a route type,
and the new device route inverse uses world size 32. CPU-built native ACL launch calls match
the API used by DeepJIT; `SymmBuffer` supplies 32 actual peer pointers.
The original EP16 branch is unchanged.

Each destination has 2 warmups, 5 measured rounds and 1 detailed profile.
TileXR 0.3.0 calibrates each round with its default 128 samples/32 warmups,
15-second timeout, no drift correction, and a 200 ms common release lead.
Missed deadlines, incomplete timing records and payload differences reject a round.
Save raw ticks, calibration metadata, incremental samples, profile traces and
shutdown checkpoints. Only successful rank exits and owned-process cleanup make
the complete run pass. Do not install the earlier signal observer.

Build on every participating host after sourcing the matching CANN environment:

```bash
bash tests/ep32_mem_probe/compile.sh /dev/shm/ep32-probe-artifacts
```

Use an isolated environment containing the tested DeepGEMM extension and the
bundled TileXR 0.3.0 wheel. On each host, supply its distinct `NODE_RANK`:

```bash
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr=7.248.102.57 --master-port=49572 \
  tests/ep32_mem_probe/runner.py --artifacts /dev/shm/ep32-probe-artifacts \
  --output /dev/shm/ep32-probe-results
```

The clock control endpoint follows MASTER_ADDR at port 49732, with domain 100
(actual port 49832). Verify that ports and devices are available before launch. All 32 ranks
must run the same files and package versions. Never overwrite an existing run.
