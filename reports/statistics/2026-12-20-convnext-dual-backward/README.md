# ConvNeXt weight and input gradients on the same matrix engine

The [addressed retention comparison](../2026-12-20-gradient-addressed-bridge/README.md)
ends with the FC2 weight gradient. This replay adds the FC2 input
gradient as a second consumer of the same late upstream gradient.
The captured input has 48 rows and 768 features. The modeled FC2
cut has 128 output columns. The original weight-gradient route
computes the six K128-aligned feature panels of (X^mathsf{T}dY).
The new input-gradient route computes (dY W^mathsf{T}), with
one complete K128 contraction per feature panel. The upstream
gradient and original weights follow the existing modeled release
and residency contract. The two captures authenticate the BF16
activation data and packet sizes. There is no native backward
measurement or regeneration of the original upstream gradient.

Reproduce the completion hashes of the addressed BF16, exact packed
and backed BF16 anchors before adding the second reader. Use the
fastest established layout of each type for every declared service
profile. Compare the three existing dispatch priorities and three
fixed matrix orders: finish weight gradients first; finish input
gradients first; or issue one weight gradient, finish input gradients,
then resume the other weight panels. This last order pays one
extra 32,768 B programming command. Each input-gradient command
pairs programming with its contraction, so it cannot suspend one
matrix context while pretending that another remains active.
FC2 retains its original K order and the weight gradient keeps
its padded original token order. No gradient contraction in this
cut needs a second K128 partial.

The input path copies the first 48 rows of the staged upstream
gradient within argument SRAM, with both directions charged. It
reads and transposes each resident FC2 weight panel, stages the
transposed block and programs it. The initial weight preparation
may overlap the preceding matrix work. The modeled 48-row FP32
returns reserve 147,456 B at separate result addresses. The
argument scratch includes the copied gradient and two weight
tiles at addresses disjoint from the old late-gradient argument
and relay. Every late programming or issue command also holds
the argument port. Checks recover a realized critical chain that
includes dependencies through all held endpoints.

## Results

Compare the fastest fixed packed or backed control with a candidate
that preserves its FC2 finish and both first-gradient deadlines.
The direct result move and old layouts share the same activation
and SRAM capacities and the same cutoff for availability of the
late upstream gradient. All values are model ticks. Both captures
give the same selected times.

| Result B/tick | Move B/tick | Best packed or backed final | Best eligible final | Selected layout and order |
| ---: | ---: | ---: | ---: | --- |
| 256 | 10 | 12,152 | 11,760 | Addressed move, weight first |
| 256 | 16 | 12,152 | 10,686 | Addressed move, weight first |
| 32 | 64 | 26,292 | 26,292 | Backed raw, input first |

At the 16 B/tick move width the selected result advances first
weight gradient from 6,421 to 5,032 and first input gradient
from 9,432 to 7,966. Its final time is 1,466 ticks earlier
(12.06%). Beginning with one weight panel and switching to the
six input panels produces the first input result earlier still,
at 5,400, but increases the final time to 10,840. The extra
weight-context programming and the longer tail are part of
that same comparison. At 10 B/tick the win after both readers
is 392 ticks, versus 130 at the previous one-reader boundary.

At the narrow result port, adding the input-gradient reader
changes the fastest tested control from packed to backed by
five ticks. That small difference depends on the declared
fixed calendars. The best addressed move there finishes in
27,042 ticks and fails to beat the backed anchor. The broader
applicability limit is the result service and the backward order,
with no demonstrated gain from the local move in this profile.
This is a fixed FC2 training cut with two exposed backward
outputs and a synthetic release contract, not full training latency.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/convnext-dual-backward-20261220).

```sh
python3 scripts/check_convnext_dual_backward.py --cohort primary --output /tmp/convnext-primary.json
python3 scripts/check_convnext_dual_backward.py --cohort independent --output /tmp/convnext-independent.json
```

[Hosted run 50673461596](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50673461596)
produced the [primary](primary.json.gz) and [independent](independent.json.gz)
comparisons with all reported calendars and both output boundaries.
