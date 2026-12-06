# Measure combine completion synchronization without premature reset

The user requests an EP64 performance experiment across BS 32, 64, 128, 256,
512, and 1024, with correctness checks optional. The experiment must not clear
controls while AIV readers or remote writers still use them. Baseline is
`c69b0dae5f113b6dceb33c0649cac13241c26c5d`. The previous two-wait deletion
`9ebdb75098c4e9071a8cc935362d35827370d7db` failed with AICore errors and yielded
no candidate performance samples; it must not be reported as a speedup.

## Execution contract

1. Remove only retirement waits and control clearing from the main mixed kernel.
   Preserve input-ready polling, epilogue completion, combine push retirement,
   and output-store completion: these are dependencies of the computation.
2. Launch `mega_moe_cleanup_impl` on the same stream after the mixed kernel.
   Main-kernel completion retires every local reader. Cleanup waits for the
   final sentinel from every peer, then all cleanup cores rendezvous before
   resetting the original control fields and publishing the retired epoch.
3. Compile both specializations before the timed launch callback, including
   the dry-run compilation path. Apply the same ordering to MTE and URMA calls.
4. Record per-launch main duration, cleanup duration, and the span from main
   start through cleanup end. Pair only ordered tasks on the same stream;
   reject missing/misordered records. The span includes the inter-kernel gap.
5. Build and package on the controller using the enrolled SSH key. Run one
   complete BS sweep per revision after occupancy checks. Retain 10 warmups,
   30 measured samples, balanced routing, and the existing clock alignment.
   Report main-only improvement separately from complete device-span change.

## Verification and limits

CPU tests exercise the binary profiler parser and paired timing boundaries.
Independent review checks workspace lifetime and synchronization ordering.
Host build is separate from device compilation and hardware execution. Begin
hardware validation with a bounded run; stop on an exception and retain logs.
No NPU resets, unrelated process termination, or replay after unknown effects.
The extra cleanup launch changes scheduling and adds overhead: main-only timing
is an ablation estimate, not a production optimization claim. Normal completion
without numerical checks is not a correctness result.
