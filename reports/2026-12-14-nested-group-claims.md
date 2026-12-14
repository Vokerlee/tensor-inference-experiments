# Nested accumulation: guard labels and a batched identification control

The fixed-source construction passed its first bounded hosted validation at
[`07337bbf2092048bd00361aa98a1a3c39bb9702b`](https://github.com/Vokerlee/tensor-inference-experiments/tree/07337bbf2092048bd00361aa98a1a3c39bb9702b),
tag `research/nested-group-claims-source-20261214`,
[run 49225771959](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49225771959).
Eight contracts passed. A separate integer-lattice oracle replayed every
specified partial sum and readout and rejected six corrupted evidence variants.

## Fixed sources and declared arithmetic

For each level L from 1 through 7, H = 2^L and K = 2H. The same normal-BF16
1-by-K LHS and K-by-128 RHS are used for every model and every later readout.
The LHS contains ones. Each of the L active RHS columns contains one, 2^-23,
and two opposite 2^-24 pulses at the predeclared positions; other entries and
remaining columns are zero. The initial FP32 output vector is zero.

Model j groups 2^j scalar products. It computes each group exactly, rounds its
partial to FP32 nearest-even, and adds that partial to the FP32 accumulator
with nearest-even rounding in increasing K order. This specifies a numerical
model, not a measured processor or an assumed GPU instruction. The input words
are unchanged; there is no input quantization discrepancy in this experiment.

The producer evaluates the original operands using exact rational group sums.
Its binary64-to-binary32 conversion is restricted to exact dyadics with at most
25 significant bits. The independent auditor decodes the BF16 words onto a
2^-24 integer lattice and uses quotient, remainder and ties-even parity. It
imports neither the producer nor its rounding helper. It checks full group
boundaries, rational partials, partial/result words, readout stages and all
128 final words, including the zero columns.

## Complete finite outcomes

| Preserved object | Count |
| --- | ---: |
| Fixed source families | 7 |
| Declared arithmetic models across families | 35 |
| Active output traces | 168 |
| Group updates | 6,096 |
| Complete output words | 4,480 |
| Binary label words | 508 |
| Actual FP32 scalar readouts | 3,584 |
| Constant label words | 14 |
| Nonconstant label words | 494 |
| Endpoint agreement with an interior disagreement | 240 |

Each active output was either 0x3f800001 or 0x3f800002 in the predicted step
pattern. For every prescribed binary label word, the recorded linear readout
returned exactly positive or negative 2^-23 as prescribed for that model.
No readout was a threshold tie. The 240 endpoint conflicts are an exhaustive
count inside this constructed family, not a prevalence estimate for networks.

The complete active output vector uniquely identifies the declared model.
With no external model information, a nonconstant label word needs at least
one probe; the same full-vector probe suffices for both identification and
its label. All 494 such words therefore have the same minimum call count of
one for these two objectives. The 14 constant words need zero claim probes.
These controls rule out a nontrivial call-count advantage against an equally
batched identification baseline in this family.

## Physical scope and retained evidence

A logical probe can contain multiple K panels. K = 256 uses two BF16 K128
panels; it does not mean one cycle. The records include dense/padded LHS and
RHS bytes and a 512-byte final vector. Every exported partial would also have
128 FP32 words, but its count and timing are unspecified. These operands fit
the shared 2 MiB argument memory. Call counts do not price variable K,
accumulator preload, gating, setup or partial returns, and do not establish
optimal total service, native energy or neural quality.

The [complete evidence ZIP](statistics/2026-12-14-nested-group-claims/evidence.zip)
contains sources.json, trajectories.jsonl, claims.jsonl, probes.json, report.json,
oracle-trajectories.jsonl and audit.json. It preserves all cases, not selected
examples: 47,864 compressed bytes and 2,413,844 raw member bytes. Its SHA256 is
`a1f6b69172e5d7acafe0ee585bbb1fd967c842e728f2aaa43839e28f53d94b06`.
The [manifest](statistics/2026-12-14-nested-group-claims/manifest.json) binds all
six source/dependency files and the frozen protocol hash. The
[full hosted log](statistics/2026-12-14-nested-group-claims/hosted.log.gz) preserves
131,143 raw bytes, with a checked lossless gzip round trip. No local numerical
execution, package installation, new model, cache or uploaded artifact was used.

The hosted test/producer/auditor wall times were 2.28/0.65/0.75 seconds, with
maximum RSS 22,440/28,992/45,572 KiB. These are verification resources only.
General proofs and later monotone-error, shorter-probe and preloaded-accumulator
extensions are outside this executed protocol; its result must not be extended
to other arithmetic or stateful adaptive trajectories without a new argument.

## Reproduction

Use the source tag above with Python 3.12.16 and no additional packages:

```sh
PYTHONPATH=scripts python -m unittest discover -s tests -p test_nested_group_claims.py -v
PYTHONPATH=scripts python scripts/probe_nested_group_claims.py --output results/nested-group-claims
PYTHONPATH=scripts python scripts/audit_nested_group_claims.py results/nested-group-claims
```

The output directory must be fresh. The scoped hosted workflow applies the
recorded memory, CPU and wall-time limits and preserves the full log capsule.
