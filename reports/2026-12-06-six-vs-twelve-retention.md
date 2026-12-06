# Result retention changes the raw-source baseline before quantization claims

Replacing the conservative twelve-plane result reservation with the verified
six-plane online inverse permits larger cohorts on the same frozen SANA decoder
shapes. This strengthens every source-format comparison. It is not a new
quantizer, an optimal physical mapping or a measured energy improvement.

All24 layer shapes are evaluated with both result models and both alternative
im2col placements. The six-plane model requires complete48-case retirement
evidence bound to the same inputs, current source hashes, output identities,
addition counts and per-panel buffer sizes. A512-byte output vector and4096-byte
control reserve are included. Historical twelve-plane fields replay unchanged.

## Geometry-dependent result

The following points minimize dense weight-context events, then source-halo
bytes, within the declared compact raw BF16, cohort-first/N/K/column schedule.
One weight bank is resident; other cache and loop-order policies remain controls.

| H x W, C -> O | Twelve-plane cohorts | Six-plane cohorts | Context ratio | Source-byte ratio |
|---|---:|---:|---:|---:|
| 32 x32,32 ->1024 |1|1|1.000|1.000|
| 64 x64,1024 ->1024 |6|6|1.000|1.000|
| 128 x128,1024 ->512 |24|24|1.000|1.000|
| 256 x256,512 ->512 |50|48|0.960|0.993|
| 512 x512,512 ->256 |200|190|0.950|0.996|
| 512 x512,256 ->256 |200|110|0.550|0.967|
| 1024 x1024,256 ->128 |798|432|0.541|0.951|
| 1024 x1024,128 ->128 |798|399|0.500|0.946|

These points leave the128KiB im2col buffer outside argument memory. If it occupies
argument memory, the preferred six-plane cohort counts become50 rather than48
for the256px C512 shapes,200 rather than190 for512px C512,117 rather than110
for512px C256, and459 rather than432 for1024px C256. C128 remains399. Placement
therefore matters once the previous result bottleneck is relaxed.

Dense matrix-vector count, transform additions and encoded-value count are
unchanged. Fewer cohorts reduce context activations under this one-active-context
schedule. Backing fetches can be much smaller when weights remain in arguments;
context payload is not automatically general-memory or external-memory traffic.
The already established [replacement comparison](2026-12-04-full-receiver-residency.md)
remains mandatory before energy conclusions. Weight-code programming and scale
metadata service also belong to separate datapaths.

The simple full-input/output/weight arrangement still exceeds64MiB on22/24
shapes. Smaller result state does not establish a complete graph-residency plan.
Source streaming/spills, other live tensors, fanout, VPU service and bank conflicts
remain outside this conditional geometry model.

## Next discriminating comparison

Raw BF16 must also be allowed K-stripe reloads, direct coordinate rematerialization
and retained weight contexts. A larger source-retained cohort is not automatically
best. Materialized post-transform INT8 in general memory may amortize repeated
frontend work, but adds writes/reads and its own residency. Evaluate these controls
with the producer-coded path before attributing capacity or energy to that path.
Do not repeat producer-POT8 or linear8 post-quantization as a new candidate:
the [existing study](2026-12-05-producer-exact-winograd.md) already finds worse
local errors than the stronger raw-source post8 control.

The [complete evidence](statistics/2026-12-06-six-vs-twelve-retention/README.md)
contains all frontier points and exact reservations. Sixteen relevant tests
validate model storage, unchanged dense arithmetic and evidence linkage/rejection.
No tensors or checkpoints are loaded by this geometry run.

At clean public source ebe5250f with the old inputs and retirement report chain:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_raw_winograd_retention.py --source results/raw-winograd-frontends-20261206/report.json --output results/raw-retention-six-vs-twelve-20261206 --result-model both --retirement-proof results/online-winograd-scatter-20261206/report.json
```

Use a fresh destination and recorded limits. Logical state and byte counts do
not provide target timing, power or energy.
