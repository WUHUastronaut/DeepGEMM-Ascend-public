# Direct TileXR foundation comparison

`tilexr_domain` calls `TileXRCommInitRankMemoryDomain`,
`TileXRGetCommArgsHost` and `TileXRCommDestroy` in the actual vendored
`tilexr-0.3.0-cp312-cp312-linux_aarch64.whl`. It does not reproduce TileXR IPC
setup in Python. The runtime owns allocation, IPC exchange, mapping and cleanup.
The probe passes the returned logical peer addresses to the unchanged MEM kernel;
it does not add another rank offset or free these addresses itself.

The binding deliberately accepts only `libtile-comm.so` SHA256
`885a0b341ad7cdd12c5d8e24c1627afa79be3e563abbad2bbe084cafae5b8408`.
This wheel has APIs beyond the reference checkout, so assuming its complete
`CommArgs` matches the current source would be unsafe. The binding reads only
the prefix verified against this ELF's AArch64 instructions:

- `TileXRComm::GetCommArgs` at `0x3fc364` returns `this + 0x1938`.
- `SyncCommArgs` writes rank, local rank, world and local world at object offsets
  `0x1938`, `0x193c`, `0x1940`, `0x1944` respectively.
- Its peer loop writes pointer `i` at `this + (i + 0x328)*8 + 0x10`, hence
  `CommArgs + 24 + i*8`. The binding reads at most the first 32 entries.
- `TileXRGetCommArgsHost` calls that getter and writes its result through its
  second pointer argument. `TileXRCommInitRankMemoryDomain` forwards domain,
  default buffer size 8 MiB, world, rank and the output communicator pointer.

Runtime checks reject a different library, mismatched rank/world, null or
misaligned peer addresses. No trailing fields or private object offsets are
accessed at runtime. A different wheel requires a fresh ABI check before use.

The HCCL baseline and TileXR cases run on the same hosts with the same 16-AIV
launch, one active worker, one sender, 12 rows / 61,440 bytes, target cards 0/4,
two warmups, five measurements, one profile, and TileXR clock alignment.
Only the memory domain changes. TileXR checks cover the 1,310,720-byte logical
business window and an adjacent 4096-byte guard, safely within its default
workspace; they do not memset its raw allocation, barrier slot or other metadata.
The clock uses a separate memory domain and socket port.

This evaluates TileXR's memory foundation with our matched MTE workload. It does
not benchmark the complete TileXR EP dispatch/combine algorithm or its UDMA path.
