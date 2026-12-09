# Control-preserving projection pilot evidence

Complete constructed first-chunk inputs, outputs, error and panel ledgers.

`manifest.json` binds every member of `evidence.zip`, both executed producer
interfaces and their public source revisions. One shared 110-array NPZ preserves
the complete constructed inputs and outputs without duplicating them between
versions. No downloaded checkpoint or new network capture is included.

From the experiments repository root, using its pinned Python dependencies:

```sh
python3 reports/statistics/2026-12-09-control-first-projection/audit.py
```

The audit verifies every hash and independently reconstructs outputs through
explicit dense temporal matrices and Torch FP8 conversion. It checks prepared
weight norms, source and content envelopes, unrolled scan bounds, normalization,
all precision decisions, summary counts and native panel ledgers. Both versions
repeat the same eight constructed cases; they are not independent samples.
The second interface separates prepared weight summaries from runtime decisions.

Eight successful prerequisite resource receipts and one failed packaging receipt
are preserved. The packaging attempt lacked the locally fetched public merge
object and produced no archive; fetching it resolved the failure. No numerical
threshold was changed. The initial partial audit log is retained, while the
archived audit source is the later complete implementation replayed here.
An initial shell attempt using unavailable `python` started no experiment;
subsequent invocations used `python3`.

Recorded jobs used a 3 GiB memory maximum, no swap, two CPUs, a 2560 MiB high
threshold and a live Windows free-space floor of 4 GiB. Keep comparable resource
limits for replay. Float64 numerical checks of real-arithmetic bounds do not
constitute an outward-rounded certificate for a particular chip's arithmetic.
