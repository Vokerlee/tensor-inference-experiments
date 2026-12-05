# Exact spatial F2 recoding: headroom is not a free fast path

Two existing SANA-Sprint/DC-AE inputs provide24 native3×3 operators each.
The probe evaluates4104 group/precision/recoding cases on the frozen samples;
an independent implementation checks every saved mask, range and work counter.
It also checks856 corrected integer output columns at selected rows. No
modified neural network is executed. Peak RSS is789912KiB for the producer
and795980KiB for the auditor; CPU duration is not target accelerator time.

## Numerical contract

Source regions are6×6, with four adjacent4×4 input tiles. A current containing
power-of-two scale is shared over each region and live channel group of at
most256 values. Weight scales are per output column/group, shared over all
nine spatial taps. Each comparison consumes the **same quantized source and
weight codes**. Widths6/7/8 are separate baselines, not interchangeable quality
points. Independent region quantization is not a complete shared-grid encoder.

The integer input transform is the usual F2 B matrix. The weight transform
uses H=2G on each axis, avoiding fractional coefficients; the spatial inverse
numerator is divided by four. For each transformed plane, let x and w denote
the original integer vectors over live channels. Offsets a and b recode them
as x′=x−a and w′=w−b. Exact dot reconstruction is

```text
dot(x,w) = dot(x′,w′) + a*sum(w) + b*sum(x′).
```

Weight sums are prepared; input sums and corrections are scalar/vector work,
not extra receiving matrix products. Recoding selects integer midpoints only
for overflowing planes. Source variants shift no plane, only the DC plane,
or every overflowing plane; weights use no offset or per-plane offsets.
There is no clipping/requantization. A guard requires all remaining live codes
to fit[-127,127]; otherwise the identical source codes use direct convolution.
Padding outside live channels remains zero instead of being recentered.

This is an integer-value contract, **not FP32 bit identity**. Corrected
intermediates/outputs can exceed2²⁴ even when individual INT8/K256 products
are exact in FP32. An implementation needs a suitable integer correction/
inverse path or an explicit floating error contract. No such hardware is
implemented here. INT8/K256/N128 is a proposed mode, distinct from FP8.

## Strong direct control and results

The direct path concatenates all nine live taps **before** K256 padding and
skips actual zero source vectors. For C128 this gives20 vectors per four
outputs, versus a weaker36-vector tap-separated comparison. At C32 it gives8,
so sixteen-plane F2 cannot win merely through its algebraic product count.
Every output panel is included. Each input has284778 direct sampled vectors.

The following rows use per-plane offsets for both operands. “Repacked” freely
groups individually eligible weight columns per reduction stage and pads each
fast/direct subgroup toN128. It permits extra output scatter, mode/bank setup
and permutations without pricing them, so it is only an opportunity ceiling.

| Source / weights | Original panels: saved vectors, input0 / input1 | Free regrouping: saved vectors, input0 / input1 |
|---|---:|---:|
| A8 / W8 | 0 / 0 | 817 /997 (0.287% /0.350%) |
| A8 / W7 | 0 / 0 | 5485 /6427 (1.926% /2.257%) |
| A8 / W6 | 21858 /25290 (7.675% /8.881%) | 27723 /30729 (9.735% /10.791%) |
| A7 / W7 | 0 / 0 | 38153 /37261 (13.397% /13.084%) |
| A7 / W6 | 95060 /93258 (33.380% /32.748%) | 108685 /107410 (38.165% /37.717%) |
| A6 / W6 | 105657 /105657 (37.102% /37.102%) | 121141 /121141 (42.539% /42.539%) |

At W7,7175 of17280 sampled group/output columns individually fit after
recentering, yet no originalN128 panel fits in its entirety. One bad column
can therefore veto many otherwise legal products. Source eligibility alone
does not identify the bottleneck. Regrouping still leaves little A8/W8 gain.
These are sampled component counts, not full-decoder energy percentages.

## Costs retained rather than inferred away

For A8/W6, original-panel recoding performs122686/126817 source-offset and
4039/4505 weight-offset scalar multiplications. The explicit correction graph
also adds one result per nonzero correction. Its selected input sums need
1242016/1413424 scalar additions, plus717184/793568 input recentering
subtractions in the declared screen. The strong overlap-shared F2 source
transform costs15654912 additions, and collecting both range endpoints costs
17813504 comparisons. When prepared weights rule out every panel, a deployed
controller could bypass input-side testing; the counters are not a claim that
all this work is unavoidable on every rejected group.

Keeping every compared layer/group bank gives70778880 transformed-core
weight bytes versus36864000 direct quantized weight bytes, plus1105920 weight
sum bytes and552960 weight-offset bytes. These are aggregate bank payloads,
not simultaneous residency or compulsory transfer counts. Admission could omit
unused banks. Original weights remain needed for direct fallbacks. Source
quantization, offset delivery, padded physical words, inverse/output storage,
ports and programmed-weight switching must also be charged. A reduction in
issued vectors establishes neither lower energy nor higher throughput.

## Decision and prior art

Reject this specific A8/W8 affine-only variant as a leading optimization:
even the free-repacking ceiling is tiny. Preserve the A8/W6 and lower-width
opportunities as conditional controls, pending complete quality and cost tests.
The no-offset A6/W6 control already saves50460 vectors (17.719%); attributing
all the recoded gain to dynamic offsets would be incorrect. The prior
post-transform quantized F2/SFC and one-axis controls have different numerical
contracts and remain required comparators for any subsequent full-network run.

[MediaTek US10977001B2](https://patents.google.com/patent/US10977001B2/en)
already discloses two-sided affine corrections, activation sums and their
Winograd use. [NVDLA precision documentation](https://nvdla.org/hw/v1/ias/precision.html)
also describes weight-sum compensation and offset-consistent padding. Filtering,
midpoint recentering and generic correction hardware are not new contributions.
This experiment discriminates particular fixed-interface/runtime opportunities.

## Reproduction and retained data

[Immutable evidence capsule](statistics/2026-12-05-spatial-affine-winograd)
contains all48 NPZ containers, both complete JSON reports and both execution
logs, including every zero-gain mode. Existing parent captures are referenced
by hashes instead of copied. The pinned checkpoint revision and full file hash
are in each parent record. Runs use public revisions52f1acd6 (probe) and
7bb386e1 (audit), NumPy2.5.4, Torch2.11.0+cu128 and safetensors0.8.0; no GPU
work, model downloads, extra dependency set or simulated chip timing is used.
Nineteen relevant tests pass, including changed-mask and counter rejection.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_spatial_affine_winograd.py \
  --capture results/sana-discovery-common-winograd-observer-20261202/report.json \
            results/sana-followup-common-winograd-observer-20261202/report.json \
  --output results/spatial-affine-winograd-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_spatial_affine_winograd.py \
  --source results/spatial-affine-winograd-replay/report.json \
  --output results/spatial-affine-winograd-audit-replay
```
