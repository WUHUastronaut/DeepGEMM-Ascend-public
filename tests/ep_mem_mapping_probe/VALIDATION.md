# MEM mapping comparison, 2026-12-16

## Actual TileXR foundation: destination split remains

Run `ep16-4abdd6b8-tilexr-foundation-v1`, source revision
`2affd6e8aa9e442d96bbd6bc5e13960eadfea4be`, directly called the vendored
TileXR 0.3.0 memory-only domain. TileXR owned the allocation, IPC exchange,
peer mapping and destruction. Its logical peer addresses were used as returned;
the probe added no further rank offset. See [TILEXR_ABI.md](TILEXR_ABI.md) for
the pinned library identity and verified ABI prefix.

The original HCCL baseline and TileXR domain used identical previously compiled
MTE kernels, one sender (rank 0), one active worker, 12 rows / 61,440 bytes,
BS64/TopK6 routing, two warmups, five timing samples and one profile per target.
Target ranks 8 and 12 are local devices 0 and 4 of the second host.

| Memory foundation | Card 0 p50 us | Card 4 p50 us | Card 0 profiled MTE3 drain us | Card 4 profiled MTE3 drain us |
|---|---:|---:|---:|---:|
| Original HCCL mapping | 4.275 | 24.290 | 2.132 | 19.684 |
| Actual TileXR memory-only domain | 4.274 | 24.209 | 1.983 | 19.910 |

Both node launchers exited 0, four cases passed, and no owned processes remained.
A separate read-only harvest verified all 16 ranks, 32 rounds per rank, matching
case summaries, payload and guard checks, a common reference for every round,
and the actual TileXR library hash. Clock package 0.3.0 / module SHA256
`0de6f9e3671b30855bd5e4a2f8280811f363d27ff7ea6aa6b8eb7ee73ed05ba2`
was used throughout.

The controller marked `performance_contended=true`, so these are measurements
from a run with an occupancy/interference indication, not an uncontended
performance baseline. The same destination split had also been reproduced by
the earlier uncontended EP32 MEM probe.

Switching to the actual TileXR memory foundation did not eliminate the roughly
5.7x destination split in this matched workload. The longer destination still
spends most of its time draining MTE3. This does not identify the physical port,
DIE, routing, memory placement or caching mechanism responsible, and does not
measure the complete TileXR EP algorithm or URMA transport.

Four standalone traces and all per-rank records were exported to
`D:\project\moegaMoePod\benchMark测试\ep-tilexr-foundation-20261216`:
`hccl_exact-peer08.perfetto.json`, `hccl_exact-peer12.perfetto.json`,
`tilexr_domain-peer08.perfetto.json`, `tilexr_domain-peer12.perfetto.json`.
`run-v1.json` and `verification.json` retain the execution and independent
verification receipts. TileXR checks cover the logical business view plus a
4096-byte guard; HCCL checks cover the whole probe allocation.

## Earlier partial HCCL layout measurements

The HCCL portion reproduced the destination split and did not eliminate it by
matching the TileXR memory-domain allocation size or adding rank × 1024 bytes
to both the local logical window and each mapped peer's logical window.

Run `ep16-4abdd6b8-mapping-v1` used probe revision
`6c9b9f958487f308b5b5c06731c35eef2c19d862` and native extension baseline
`45eeffdc144a182250ca12b277b474cebe62fed2`, on the original two Ascend950DT
hosts. Each target used one sender, one worker and 60 KiB, with two warmups,
five measurements and one profile. All 16 ranks recorded the same six completed
HCCL cases, with payload and allocation-guard verification.

| HCCL layout | Allocation bytes | Logical rank stride | Target local card 0 p50 us | Target local card 4 p50 us |
|---|---:|---:|---:|---:|
| Original | 1,310,720 | 0 | 4.177 | 24.410 |
| Padded | 13,632,000 | 0 | 3.969 | 24.029 |
| Same padded allocation, shifted view | 13,632,000 | 1024 | 4.107 | 24.203 |

The independent IPC stage did not reach measurement: its export key was
incorrectly decoded as ASCII. Valid keys contained non-ASCII bytes. The run
therefore remains NOT_PASS despite the completed HCCL measurements. Both node
launchers exited 1; the controller confirmed no owned processes remained.
This result does not yet evaluate a complete independent IPC memory domain.

The later revision preserves opaque key bytes and adds a CPU regression for
exchange, import and close ordering. The direct TileXR comparison above uses
the vendored runtime itself. The completed padded/shifted HCCL comparisons
were retained rather than replayed.
The independent ACL IPC controls remain available but are not TileXR itself.

Green evidence is saved under
`D:\project\moegaMoePod\benchMark测试\ep-mapping-20261216`, including
`diagnose-v1.json`. Per-rank incremental samples and six profile traces remain
under each node's `/dev/shm/ep-mapping-4abdd6b8-v1-nodeN/mapping-run-v1`.

## Reversing the physical direction: the same split at the other receiver

Case `original-mem-58to57-v1` of the direction batch passed. Physical host .58
sent to each local card of .57, using one sender, one worker, 12 rows / 60 KiB,
two warmups, five measurements and one profile per target. This case used
revision `ca9264f1e74a9bc1042224062d81888811d81e5b`; compiled MEM binaries were
unchanged from the preceding mapping probe. All 16 ranks and 64 rounds per rank
passed payload, guard and common-reference verification.

| Receiver local card | p50 us | Profiled MTE3 drain us |
|---|---:|---:|
| 0 | 4.041 | 1.762 |
| 1 | 4.162 | 1.851 |
| 2 | 4.097 | 1.707 |
| 3 | 4.060 | 1.899 |
| 4 | 24.354 | 19.874 |
| 5 | 24.372 | 19.759 |
| 6 | 24.643 | 19.669 |
| 7 | 24.453 | 19.541 |

The controller marked interference during this case. Reversing the host roles
still reproduced the destination-local-card grouping, so it is not specific to
host .58 being the receiver. The physical mechanism is not established.
Eight traces and per-rank records are saved under
`D:\project\moegaMoePod\benchMark测试\transport-direction-20261216\original-mem-58to57-v1`.

The entire original direction batch ended `WAITING_IDLE`, not PASS: its first
URMA case failed the receiver reference check later corrected in revision
`8b37b233b275103144ac78492db2892a860a4d5f`; the reverse URMA case did not start
before its idle wait expired. The successful reverse MEM case remains valid.
