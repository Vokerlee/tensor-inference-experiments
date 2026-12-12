# A complete encoded-data and controller boundary with cheap source bounds

The fixed SANA-operand pilot certifies complete POT INT4 codes/scales AND a
native controller update for **121/128 row/panels** using a weighted source
summary. The same source allowance certifies every raw BF16 output element
in **0/128** panels. INT8 is harder: **31/128** pass the joint predicate.
These are sufficient-certificate counts, not actual failure rates or speedups.

[Complete evidence and reproduction](statistics/2026-12-13-semantic-joins/README.md).
The independent integer auditor replays all 16,384 outputs, 6,291,456 products
per specified arithmetic model, all source allowances and all 1,024 gate-panel
records. It imports no producer rounding or certificate routine.

## Fixed reference and causal boundary

The inputs are the same four previously captured, already-scaled BF16 SANA
Sprint 0.6B decoder arguments. All four prior fixed positions per argument are
retained: corners (0,0), (0,31), (31,31), and (15,15). Only the pinned
1,179,648-byte decoder.conv_in.weight tensor slice is fetched on the hosted
runner and rounded to BF16. No checkpoint, model forward or image is generated.
This is a declared **bias-free linear operation using captured operands**,
not execution of the complete original convolution layer or neural network.

Flattening is channel/ky/kx. The real K288 reduction uses physical K128 parts
128,128,32, with 96 known zeros in its last part. All 1024 output columns form
eight N128 panels. M16 is the fixed sample; M128 is not an architecture rule.
The 128 panels are paired portions of one operator sample, not 128 networks.

The reference uses unfused FP32 products and ordered partial sums. The candidate
uses four explicitly interleaved FP32 chains in each physical part, with
specified ordered chain merges. Both merge the three partial results in the
same order and convert the completed output once to BF16 nearest-even.
Products must be exact normal FP32 or zero; nonnormal nonzero products and
intermediate overflow are rejected, not removed from the sample. No BLAS or
custom-device rounding graph is assumed equivalent.

The output encoding is proposed symmetric POT INT4/INT8, limits 7/127,
nearest-even codes and the minimal containing current-input scale per N128
row. The zero group has an explicit zero header and positive-zero reconstruction.
These encodings are **not existing native INT modes** of the target device.
All reference/candidate codes, headers and finite BF16 reconstructions are
retained. In this sample all actual code/header/controller differences are zero.
Uncertified therefore does not mean incorrect.

One isolated observer fixture starts from BF16 stateone and modezero. It
updates with Q16(RN32(RN32(s/2)+RN32(A/2))), where A is the BF16 absolute
maximum. Thresholds 0.5 and 2 select low/high mode inclusively and preserve the
preceding mode inside the deadband. Complete-update certification preserves
both the next BF16 statistic and mode. Mode-only certification is weaker.
The two output encodings are reported as a fixed menu; no favorable mode-to-
precision policy is selected from these results. The fixtures are not a
connected closed-loop neural trajectory.

## Directly obtained source bounds

For each N128 panel, prepare beta_k=max_j(abs(W_kj)). The weighted live
summary S=sum_k(abs(x_k)*beta_k) bounds every absolute dot product in that
panel. A second baseline uses a live row L2 norm and prepared column L2 norms.
Their pointwise minimum is the combined bound. The diagnostic allowance uses
the full per-output absolute-product sum; it is deliberately expensive.

Classical gamma-depth allowances cover reference and candidate roundoff.
Conservative depths are 131 and 39, including zero-initial additions and final
partial merges. All preparation, sums, products and square roots round outward.
The independent dyadic oracle checks every stored allowance and realized
reference/candidate discrepancy. This is a standard roundoff/norm construction,
not a new bound theorem.

Candidate-centred intervals are converted to BF16 before bounding the maximum
and POT headers. A data certificate requires equal endpoint codes AND scale
metadata. A controller certificate requires equal complete native updates at
the maximum endpoints; this can succeed without an exact raw maximum. The
joint gate is their conjunction. The reference entry state must already match;
raw-value fanouts or deferred queries need additional contracts.

## All certificate counts

Every denominator is128. Raw BF16 full-element box certificates are zero for
all four allowances and both encodings.

| Source allowance | Exact BF16 maximum | Complete controller update | INT4 data | INT4 joint | INT8 data | INT8 joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted row/panel |124|127|122|121|31|31|
| Row/column L2 |124|127|119|118|31|31|
| Minimum of both |124|127|122|121|34|34|
| Full absolute-product diagnostic |127|128|127|127|87|87|

All 128 mode-only and scale-header certificates pass for every allowance.
The three cheap-bound panels with a certified update but an uncertified raw
maximum demonstrate the distinction between an observation and its effect.
Data and control need separate checks: for cheap INT4, adding the full
controller requirement removes one accepted panel. In this fixture, controller
uncertainty is a much smaller coverage obstacle than INT8 data uncertainty.
Neither observation establishes behavior over other controller initial states,
thresholds, operators or future requests.

## Paid work, retained limitations and next question

The weighted live summary performs 49,152 scalar products and 65,408 upper tree
additions over this sample. Its prepared beta bank has 3,072 FP32 scalars.
The L2 alternative needs 6,144 live squares,8,176 tree additions,16 roots, and
16,384 norm products, plus coefficient application. Column-norm preparation
has 393,216 squares,523,264 tree additions and 1,024 roots. Both prepared banks
and one coefficient occupy 16,388 scalar-payload bytes before alignment/service.
The independent auditor checks all counts; explicit zero padding is included.

The diagnostic needs 6,291,456 additional absolute products and 8,372,224 tree
additions. It is an information-rich control, not a cheap hardware observer.
Endpoint scans, encoding, checks, metadata access, retained source inputs,
allocation and fallback remain additional work. These scalar counts are not
transactions, pipeline latency, complete peak memory, energy or implementation
speed. Candidate/reference work in this numerical probe is not a timed optimized
simulator comparison.

The old [selective exact-output timing result](2026-11-24-selective-reference.md)
and [quantized-reference prefix implementation](2026-12-09-quantized-reference-prefixes.md)
remain negative. The latter already certified complete codes/scales with a
source-bound comparator. The present result supplies cheap-bound joint-effect
coverage on a fixed real-operand sample; it does not overturn either timing
result or establish novelty from adding a conjunction. Rounding-cell synthesis
is established by [RLibm](https://arxiv.org/html/2104.04043v1), and selective
precise recovery by [Rumba](https://doi.org/10.1145/2749469.2750371).

A strong exact data/control join is one constructive baseline for faithful
simulation. A broader subsequent question is whether reference controller
intervals can be propagated while current decisions and encoded data stay
certified, deferring paid causal replay until needed. Restoring one current
maximum does not recover an unknown past filter state. Any such method needs
an explicit replay/retention bound and comparison against existing checkpoint,
abstract-interpretation and quality-recovery apparatus. Another network or
threshold sweep alone would not answer that scientific question.
