# MEM mapping and TileXR-style logical windows

This experiment tests whether changing allocation layout and peer mappings
removes the local-card 0/4 latency split, using the same single-worker MTE
implementation and 60 KiB payload as the earlier EP16/EP32 probes.

The TileXR memory-only domain separates allocation bases from logical windows:
the owner exposes `allocation + rank * 1024`, while each importer exposes
`imported_allocation[peer] + peer * 1024`. Allocation/import handles retain the
unshifted base for export, close and free. The default domain reserves 8 MiB
workspace + 4 MiB flags + 1 MiB padding + a 512-byte barrier slot. The reference
is TileXR revision `59d0a90dd38263fde5dac5b374dd8990bf3e8d2f`, files
`src/comm/tilexr_peer_memory_layout.h` and `src/comm/tilexr_comm.cpp`.

The layout controls implement that address-layout contract independently. Business data
keeps its existing 1280 KiB view; unused allocation bytes are guards. It does not
link TileXR communication source or reproduce its complete EP data layout.
The additional `tilexr_domain` mode directly calls the actual TileXR 0.3.0
memory-only domain, using its returned logical peer addresses without another
rank offset. The pinned-library ABI and verification boundary are documented in
[TILEXR_ABI.md](TILEXR_ABI.md). TileXR also provides the separate clock domain.

| Mode | Allocation/mapping | Allocation bytes | Logical-window offset |
|---|---|---:|---|
| hccl_exact | Original HCCL SymmBuffer | 1,310,720 | 0 |
| hccl_padded | HCCL SymmBuffer | 13 MiB + 512 | 0 |
| hccl_shifted | Same padded HCCL allocation/mapping | 13 MiB + 512 | rank × 1024 |
| ipc_padded | Dedicated ACL allocation and IPC mapping | 13 MiB + 512 | 0 |
| ipc_shifted | Same dedicated IPC allocation/mapping | 13 MiB + 512 | rank × 1024 |
| tilexr_domain | Actual vendored TileXR memory-only runtime | Runtime owned | Already applied by TileXR |

The kernel receives the local logical pointer and
`remote_logical[peer] - local_logical`. Adding a peer offset without shifting the
owner's receive view would address the wrong bytes. CPU tests exercise both
signs of the delta, all ranks, bounds, and the existing BS64/TopK6 routes.
The original HCCL address calculation is self-consistent; absence of TileXR's
optional offset is not by itself a correctness bug or a demonstrated cause of
the performance difference.

Run the 16-rank case on the original two hosts first. Rank 0 sends to ranks 8/12
(receiving local cards 0/4), with 2 warmups, 5 measurements and 1 profile per
mode/target: the default five controls give 10 cases and 80 rounds per rank.
For the direct foundation comparison pass `--modes hccl_exact tilexr_domain`: four
cases and 32 rounds per rank. `--world 32` additionally tests
16/20 and 24/28, requiring four hosts. All ranks check source bytes, receive holes and guards. The layout controls
check the entire allocation; the direct TileXR mode checks only its business
view plus a 4096-byte guard, preserving runtime metadata. Each round has fresh payload
initialization, TileXR calibration, a common release reference and MTE3 drain.
Allocation, initialization, IPC setup, verification and cleanup are outside the
kernel interval. A candidate only counts as an improvement if the baseline split
is reproduced in the same run and correctness remains unchanged.

IPC uses ACL export/import APIs with PID validation and explicit peer-access
enablement. These APIs are checked against the target CANN headers; this is a
layout comparison rather than a claim of identical runtime implementation to
TileXR's legacy `rtIpc*` path. HCCL cases run first and retain incremental records
if the independent IPC setup fails.

Build in an isolated tree with the tested native extension available:

```bash
python3 -m unittest discover -s tests/ep_mem_mapping_probe -p 'test_*.py'
bash tests/ep_mem_mapping_probe/compile.sh /dev/shm/mem-mapping-artifacts
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr=7.248.102.57 --master-port=49614 \
  tests/ep_mem_mapping_probe/runner.py --world 16 \
  --artifacts /dev/shm/mem-mapping-artifacts --output /dev/shm/mem-mapping-results
```

The clock endpoint uses MASTER_ADDR:49778 and domain 100 (actual port 49878).
The direct TileXR data domain uses MASTER_ADDR:49776 and domain 101 (actual port
49877).
Use an idle-gated, bounded run and a fresh output directory. Do not replace
production allocations until hardware measurements validate a candidate.

IPC lifecycle matters: every ACL import is closed by its key, all importers
finish closing before the exporter closes its key, and only then is the owner
allocation freed. Mixing `aclrtIpcMemImportByKey` with a pointer-based close API
does not establish that contract. Partial or failed runs remain NOT_PASS even
when individual completed measurements passed.

The 65-byte IPC export key is opaque. Preserve `ctypes` buffer `.raw` bytes and
exchange them as bytes through `all_gather_object`; ASCII decoding fails on
valid keys, while `.value` can truncate embedded NUL bytes. The regression test
covers binary-key exchange, import and importer-before-exporter close ordering.

For receiver-card and direction comparisons, use `--peers` to list remote ranks
and `--clock-endpoint` / `--clock-domain` to isolate the clock service. In a
16-rank run, `--peers 8 9 10 11 12 13 14 15 --modes hccl_exact` tests every
card of the receiving host. Swap the ordered host list to reverse direction;
the single sender remains logical rank 0 and still sends 12 rows / 60 KiB.
