# Ablate combine completion before final reduce

## Corrected scope, 2026-12-06

The user clarified that the target is synchronization between combine payload
transfers and final reduce, including send completion, peer completion status,
and cross-core rendezvous. The earlier experiment only moved retirement after
reduce and therefore did not measure this target. Numerical correctness may be
ignored, but payload transfers and reduce must still run, and reusable control
state must not be reset while any peer still writes the preceding invocation.

The tested configuration is EP64, low_latency=1, shared experts=1,
BS 32/64/128/256/512/1024. The auto policy uses MTE for BS 32/64/128, URMA V0
for BS 256 and URMA V5 for BS 512/1024. No early reduction runs in the LL compute loops.
Final reduction previously checked readiness per input via combine_ready_prefix;
it was not a single global all-ranks barrier before all token reduction.

## Implementation contract

1. In the LL final reduce call, bypass routed-input readiness checks in
   advance_combine_reduce. Preserve valid routing metadata and actual input
   loads, reduction arithmetic, and output stores. Preserve shared-expert
   compute readiness: it is not routed combine-transfer completion.
2. Remove both sides of kCombinePushRetiredID (AIV0 arrival/wait and AIV1
   arrival/wait). Remove LL peer completion publication from the main kernel.
   Keep local pipe dependencies needed to reuse UB and actual transport
   submissions. Move the final URMA CQ retirement into cleanup too. Intermediate
   capacity checks and ring-buffer retirement during sending still apply.
   Skip the final LL ring-window publication and final V4 segment drain where
   there is no subsequent reuse; retain all intermediate and mixed-pass drains.
3. In the existing same-stream cleanup, publish completion to every peer after
   the entire main kernel has completed. For URMA, first read the committed SQ
   head and CQ tail from the channel and consume outstanding CQEs using the same
   wrap/owner/acknowledgment algorithm as Jetty::poll. Each AIC retires its AIV1
   queue; all AICs rendezvous before any rank-completion publication. No cleanup
   access uses the main kernel's overwritten UB jetty state.
   Drain scalar stores, wait for peer
   completions, then use the existing cleanup rendezvous and reset. The main
   kernel never resets control fields. Non-LL retains its previous ready checks
   and prefix publication, so cleanup only adds publication for LL.
4. Compare against a498698415570fe47b11a34ab788ccb8e0be5218, which already uses
   deferred cleanup but retains the pre-reduce synchronization. Do not reuse the
   failed matched-retirement test as evidence for this experiment. Report main
   duration and main-through-cleanup span separately: moving work out of main
   is not a demonstrated end-to-end removal of that work.

## Execution and evidence

Run existing CPU profiler and timer tests and independent synchronization review.
Build/package on the controller, followed by bounded hardware execution when the
64 devices are idle. Host packaging alone does not compile all JIT kernels.
Use one full BS sweep per revision, 10 warmups and 30 measured samples, retaining
balanced routing and the existing clock alignment. Verify 64 rank profiles per
BS. Stop and read logs on a failure; do not automatically rerun uncertain work.

Numerical mismatches are expected because remote rows may still be in flight
when reduction reads them. They are authorized for this latency experiment.
Main-only timing estimates the effect of removing readiness from the critical
path; it is not a production implementation or a guarantee of achievable speedup.
