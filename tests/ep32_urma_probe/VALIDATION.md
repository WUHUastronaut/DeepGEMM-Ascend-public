# Matched URMA destination measurements, 2026-12-16

## EP16, physical host .57 to .58

Case `original-urma-57to58-v2` passed at probe revision
`8b37b233b275103144ac78492db2892a860a4d5f`. It used the previously compiled
native extension from `75e09b844c59f304e5becfd04eda1f6b29910449` and unchanged
URMA kernel binaries compiled from `ca9264f1e74a9bc1042224062d81888811d81e5b`.
Only the receiver's runtime-world reference plan changed from the rejected v1
case. Native URMA code and WQE construction did not change.

Sixteen ranks joined on two Ascend950DT hosts. Rank 0 / local card 0 of .57
sent to ranks 8–15 / local cards 0–7 of .58, one target at a time. Each case
used one active worker, 12 rows of 5120 bytes (61,440 bytes), two warmups,
five timing samples and one profile. This samples a route prefix of the
BS64/TopK6 layout, rather than its complete EP16 all-to-all traffic.

EP16 uses the existing single-endpoint backend: first UBC_CTP link, lane 0,
worker 0, 32 SQ owners available per lane. The probe does not label this
endpoint as either a 6-port or 2-port endpoint. Those bandwidth-selected two
lanes belong to the separate EP32 path, which is not validated by this case.

| Target local card | p50 worker time us | Profiled CQ wait us |
|---|---:|---:|
| 0 | 13.461 | 6.336 |
| 1 | 13.465 | 6.285 |
| 2 | 13.478 | 6.134 |
| 3 | 13.478 | 6.417 |
| 4 | 13.433 | 6.482 |
| 5 | 13.446 | 6.187 |
| 6 | 13.555 | 6.332 |
| 7 | 13.547 | 6.419 |

The span of these p50 values is 0.122 us (about 0.91% of the minimum).
There is no observed local-card 0–3 versus 4–7 grouping resembling the roughly
4 versus 24 us split in the matched MEM probes. This narrows the observed
asymmetry to the MEM/MTE access path in these workloads; it does not identify
the physical port, DIE, memory attribute, cache or routing mechanism responsible.

The run was marked `performance_contended=true`, so these figures are not an
uncontended performance baseline. All eight cases passed; a separate artifact
reader verified all 16 ranks, 64 rounds per rank, received payloads and receive
holes, and a common reference for each round. Both launchers exited 0 and the
controller found no owned processes remaining. TileXR clock 0.3.0 was used,
with module SHA256
`0de6f9e3671b30855bd5e4a2f8280811f363d27ff7ea6aa6b8eb7ee73ed05ba2`.

Eight Perfetto traces, per-rank records, `run.json` and `verification.json`
are saved under
`D:\project\moegaMoePod\benchMark测试\transport-direction-20261216\original-urma-57to58-v2`.
At the read-only observation that recovered this completed case, reverse URMA
and the separate .55/.56 batch were still waiting for idle devices. No result
for those directions or EP32 URMA is established by this document.

## Earlier verifier failure

The v1 EP16 diagnostic used the default EP32 token calculation in its receive
reference, while its kernel used world 16. For peer 8, row 1 therefore expected
token 6 instead of token 4. That case remains NOT_PASS. The corrected runner
uses the explicit runtime-world plan, with CPU regression coverage. The successful
v2 measurements above use that corrected reference and the same native binaries.
