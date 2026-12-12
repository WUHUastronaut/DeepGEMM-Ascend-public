# PR40 BS128 MEM / URMA timeline

Run the same benchmark commit, synthetic inputs, LL schedule and clock calibration
with `DG_BENCH_LL_BACKEND=mem|urma`, `DG_BENCH_TOKEN_TIMELINE=1`, and
`DG_BENCH_ARRIVAL=normal|released`. Use EP64, BS128, H5120/I2304, E384,
top6, one shared expert, balanced routing and no RMSNorm. Compare fingerprints
in `rank*_inputs.json` before pairing rank/token observations.

Schema 2 adds scalar observations to unused v11 tag words without changing timer
allocation or adding pipeline waits. `timer=0` disables the recording methods.
The diagnostic build and extra scalar stores can perturb timing: use its traces
to identify dependencies, not to report production speedups.

| Boundary | Recorded evidence |
| --- | --- |
| Before backend-specific work | Kernel entry, metadata completion, AIV0 weight entry/exit, AIV1 entry/offsets/Jetty setup |
| GMM2 epilogue | Per-core/block first FIX wait, last native FIX completion, credit issue, ready publication issue; shared block tracked separately |
| MEM send | Eligibility, initial weight drain, metadata load, per-block ready/last issue, sampled row load and store issue |
| URMA send | Sampled WQE construction, flush entry, native WQE DMA completion, doorbell entry/return |
| Reduce admission | Entry, metadata prefetch, reset issue, initial credit issue, first epilogue callback, shared gate first check/miss/ready, native metadata wait |
| Reduce attempt | First and successful attempts, credit-wait issue, payload-load issue, VF issue, native V→S wait completion, output-store issue |
| Output | Existing per-lane final MTE3→S drain completion |

Blocks 0–5 are routed; block 6 is shared. Block completion records are **local to
a core**, not evidence that the whole distributed block is ready. Sampled rows
are the six routed contributions to receiver rank 0 tokens 0 and 127. The AIC
probe starts after its compute work and observes sectors sequentially. A first
positive observation after a late probe is only an arrival upper bound. Include
probe start, last miss, first sector and final sector observation and clock error
when relating a sender to a receiver.

`TOKEN_CONFIRMED` means the native V→S wait has completed and the sentinel status
accepts the reduced value in UB. It precedes the output GM store. Pipeline
`wait(MTE3,MTE2)` and `wait(MTE2,V)` timestamps are **command submission**, not
completion. No new scalar fence is inserted to measure them; the load/VF interval
therefore includes pipeline dependencies and cannot alone identify wire latency.

Compare same rank, core, token and block. Report common-anchor offsets as well as
interval durations; do not assume both runs reached the branch at the same time.
`released` holds sending until a common scheduled cycle after GMM2 and changes
pipeline overlap. It is a diagnostic control, not an end-to-end performance test.

## AIV1-only MEM ownership experiment

The experimental MEM arm assigns rows `core_idx + n * 32` to AIV1 and removes
AIV0 send work. AIV0 still drains its weight stores before reusing UB, and keeps
the previous arm's reduce geometry and overlap settings. AIV1 keeps its cached
metadata, ready-block batching, row permutation, push buffers, sentinel receive
and shared epilogue scheduling. GM metadata publication is retained for a narrow
comparison even though AIV0 no longer consumes it.

Compare against the parent 64-AIV MEM and its URMA control using identical
inputs. Scan BS32/64/128 in one initialization per arm, report timer-off rank-max
P50/P95, and use the BS128 normal timeline to compare weight exit, reduce entry,
shared FIX completion, shared gate, metadata wait and token confirmation. Verify
that AIV0 has no send records and that sampled MEM rows are sent only by AIV1.
This is an experiment, not a validated replacement for the default backend.

## Shared FIX credit attribution

The additional credit records pair AIC and AIV1 by rank, core, task sequence and
FIX stage. AIV1 retains the timestamp and task sequence of the latest
`kLinear2Empty` return in each stage and snapshots the matching generation before
its first shared FIX wait. `returned_by_task=-1` identifies an initial credit.
AIC records submission of the corresponding credit wait, first/last result store
and full event. The decoder exports these as `fix_credits` and `aic_fix`.

No additional pipeline fence is inserted. Credit return is a scalar issue
observation, not a timestamp of FIX consuming the credit. A return much earlier
than AIC wait submission argues against late credit issuance; it does not prove
which downstream memory or compute resource was busy. Preserve the native FIX
completion observations when interpreting these records. This diagnostic is
limited to the existing BS32/64/128 probe shapes with at most one shared task per
participating core.
