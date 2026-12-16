# EP32 MEM destination latency validation

The 32-rank probe reproduced the EP16 destination-dependent latency split:
local card 0 took about 4.1 us, while local card 4 took about 24.9 us on each
of three receiving hosts. Increasing the communicator to 32 ranks did not
remove the difference on this MEM implementation.

## Scope and checks

Run `ep32-4abdd6b8-memprobe-v1` completed on 2026-12-16 using four 8-card
Ascend950DT hosts. It used the native communication baseline
`45eeffdc144a182250ca12b277b474cebe62fed2` and probe source
`55008d9b22dbe7248434edeaae18291d659ff4cb`. The deployed probe used the original
fixed clock endpoint on the selected master; the later `MASTER_ADDR` change was
not part of these binaries.

All 32 ranks joined the communicator and exposed 32 peer pointers. Each round
used TileXR 0.3.0 clock calibration and a common release reference. Every rank
verified all 48 rounds, including destination payloads and untouched receive
regions. Each of six targets had two warmups, five measured rounds and one
profile. Each transfer had one sender, one active AIV worker and 61,440 bytes.
All four node launchers exited with code 0; no owned processes remained. The controller
detected no external occupancy during this run after the five-second idle gate.

The read-only harvest checked all 32 rank manifests, matching summaries,
48 rounds per rank, common reference cycles and clock frequencies, and six
profile traces. The TileXR module SHA256 was
`0de6f9e3671b30855bd5e4a2f8280811f363d27ff7ea6aa6b8eb7ee73ed05ba2`.

## Measurements

Durations are in microseconds. The p50 column uses five unprofiled samples;
the profile columns describe a separate single profiled round.

| Target rank | Receiving node | Local card | p50 | Profile total | Profile MTE3_DRAIN |
|---|---|---|---:|---:|---:|
| 8 | 1 | 0 | 4.198 | 4.099 | 1.674 |
| 12 | 1 | 4 | 24.919 | 25.227 | 20.224 |
| 16 | 2 | 0 | 4.193 | 3.944 | 1.518 |
| 20 | 2 | 4 | 25.036 | 24.914 | 20.102 |
| 24 | 3 | 0 | 4.084 | 4.241 | 1.839 |
| 28 | 3 | 4 | 24.808 | 24.250 | 19.721 |

Most of the profiled latency difference remains in MTE3 completion waiting.
The result shows that neither EP16 communicator size nor concurrent incast is
necessary to reproduce the split. It does not identify the physical link,
destination ingress, cache policy or runtime mapping responsible for it.

This experiment retains the original MEM mapping and transfer helper, with an
EP32 route inverse. It does not validate a different EP32 mapping implementation,
URMA, full hybrid sending, or bandwidth with 32 active senders.

## Saved artifacts

The green Windows destination is
`D:\project\moegaMoePod\benchMark测试\ep32-memprobe-20261216`.
It contains `run-v1.json`, `verification.json`, per-rank manifests and round
records under `node0` through `node3`, and six top-level Perfetto files:
`peer08-ep32.perfetto.json`, `peer12-ep32.perfetto.json`,
`peer16-ep32.perfetto.json`, `peer20-ep32.perfetto.json`,
`peer24-ep32.perfetto.json`, and `peer28-ep32.perfetto.json`.
Each trace contains 50 duration events for the single active worker, including
one INIT and one MTE3_DRAIN. Raw green artifacts remain in that environment.
