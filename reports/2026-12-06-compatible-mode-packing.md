# Packed tap baseline changes winners but yields little selection headroom

Packing direct/one-axis taps into physical K256 packets preserves the shared
integer operator and changes the first replay's ranking. Direct wins14 of270
groups, one-axis wins2 and F2 wins254. However,hindsight group selection saves
only about1.3% of F2 vectors, almost entirely explained by the first C32 layer.
The remaining value of per-group selection is below0.04% of F2 vectors in these
two captures. This is too little evidence to promote a complex live controller.

## Strong-control correction

The [first replay](2026-12-06-compatible-integer-modes.md) issues direct spatial
taps and one-axis width taps separately. Short C fragments can share a physical
packet: direct9C at C32 needs2 K256 packets, not9; one-axis3C needs1, not3.
The packed control preserves tap-major/channel-contiguous order and one logical
source/weight scale. Integer sums finish across all physical packets before the
same FP32 conversion/scaling. No new quantization or calibration is introduced.

A hash-bound parent check confirms every source/weight/scale identity, group
integer output, local error and final FP32 output is unchanged. All48 operators,
270 groups and3 modes again pass the independent direct FP64 integer oracle.
The old numerical result remains valid; its unpacked counter cannot reject a
properly packed selector. Both versions and that correction are preserved.

| Capture | Packed direct vectors | Packed one-axis | F2 | Hindsight per-group minimum | Hindsight fixed mode per layer |
|---|---:|---:|---:|---:|---:|
| 0 | 824259 | 379515 | 184044 | 181671 | 181724 |
| 1 | 827123 | 385840 | 189394 | 186877 | 186946 |

The final column is a post-hoc per-layer comparator, not a calibrated or deployed
algorithm. Both captures favor direct for conv_in(C32) and F2 for other layers.
Refining that decision per group saves only53/69 additional vectors. Per-row
choices, weight switching and finite-buffer costs are not evaluated by this
table. No claim follows about a universal best lowering.

## Quality and remaining costs

Outputs and local L2 remain0.02110168/0.02020871. Packing changes neither base
weight distortion nor full-network quality, which is unmeasured. Old post-A8/W8
still has a better local error/vector point; observation, storage and transfer
costs differ, so this is not total-energy dominance.

The counter executes actual signed INT8 digit dots per K256/N128 packet and
distinguishes prepared banks, source/receiver additions and digit reconstruction.
Exact coordinate trailing-zero normalization is still absent. Full finite bank
service, compressed-basis expansion, mixed-path weight programming, observer
throughput and result/source lifetime remain unpriced. No extra receiving product
is proposed for selection: three candidate executions and the dense oracle are
offline evaluation. CPU runtime is unrelated to target timing.

The [complete capsule](statistics/2026-12-06-compatible-integer-modes-packed/README.md)
retains all groups, arrays, fingerprints, parent hashes and successful resource
record. Peak host RSS792808KiB; ten receiver tests include packed/unpacked
identity at C1/32/128/256, zero gating, C/N tails and signed overflow.

## Reproduction

At sourcebbb0679e with the old inputs and original parent available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_compatible_integer_modes.py --work results/spatial-winograd-digits-20261205/report.json --output results/compatible-integer-modes-packed-20261206 --parent results/compatible-integer-modes-20261206/report.json
```

Use a fresh destination and recorded process limits. The result supports keeping
operator invariance as a validation tool while seeking a stronger quality/work/
memory frontier. It does not supply a standalone live-adaptivity contribution.
