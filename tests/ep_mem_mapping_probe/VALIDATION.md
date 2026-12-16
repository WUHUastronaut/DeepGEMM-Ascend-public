# Partial HCCL layout measurements, 2026-12-16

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

The following revision preserves the opaque key bytes and adds a CPU regression
for exchange, import and close ordering. The next hardware batch directly calls the vendored TileXR runtime to create
its memory-only domain, with an original HCCL baseline in the same run. The
completed padded/shifted HCCL comparisons are retained rather than replayed.
The independent ACL IPC controls remain available but are not TileXR itself.

Green evidence is saved under
`D:\project\moegaMoePod\benchMark测试\ep-mapping-20261216`, including
`diagnose-v1.json`. Per-rank incremental samples and six profile traces remain
under each node's `/dev/shm/ep-mapping-4abdd6b8-v1-nodeN/mapping-run-v1`.
