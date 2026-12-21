# Alignment counts and positional guards on archived FC2 weights

Use twelve spatial positions from each of three
saved ConvNeXt GRN blocks. Round the archived
source to BF16 and split each row into three
128-channel panels. Use the 96 original prepared
FC2 weight rows, taking their corresponding panel
coefficients as a fixed linear reader. This
isolates the raw linear component. It does not
simulate GRN normalization, output quality or
the physical bank map. Source hashes are checked
by the same loader as the
[earlier FC2 receiver replay](../2026-12-16-archived-grn-fc2-credit/README.md).

Choose a symmetric 127-limit minimal covering
exponent for each panel. Test a separate fine
branch at one quarter its step, with sufficient
destination code range for no saturation.
A BF16 value above the binade threshold is
guaranteed exact at the fine step. Merge summaries
that retain the two highest adjacent exponent
counts, magnitude maximum and zero count. Verify
the emitted count against the direct exponent
predicate for the entire panel and each of four
logical 32-channel cohorts.

For each of 108 panels, report the maximum bound
over all 96 readers. The reference bound is half
the fine step times the largest absolute weight
sum. A count of k exact positions allows removing
only the k smallest weight magnitudes per reader.
Four cohort counts apply this rule separately to
each cohort. The binade mask instead uses positions
for the same guarantee. The exact modulo mask
also includes smaller BF16 words which happen
to lie on the fine grid. Check the observed dot
error against all bounds. No output tolerance was
selected from the examples.

| Guard | Median reduction from cap-only | Largest reduction | Panels with zero reduction |
|---|---:|---:|---:|
| One required witness | 0% | 0% | 108 |
| One panel count | 0.146% | 1.871% | 21 |
| Four logical cohort counts | 0.364% | 2.584% | 7 |
| Positional binade mask | 7.293% | 19.020% | 0 |
| Full exact-alignment mask | 18.577% | 42.204% | 0 |

The median guaranteed count is seven out of 128,
with range one to nineteen. The exact modulo count
has median 22 and range four to 42. The observed
linear error has median 10.169% of the cap-only
bound. These are panels from a shared archive and
do not represent independent statistical trials.

Ignoring physical alignment, one output count
needs eight bits, four 32-lane counts need 24
bits, and either positional mask needs 128 bits.
These sizes exclude the live producer summary,
the receiver's guard computation and subsequent
transport. The counts are cheap to accumulate
in principle, but the replay does not establish
a latency or a format-selection benefit.
The conditional fine-grid comparison builds on
the [finite-format witness control](../2026-12-21-float-scale-witness/README.md).

```sh
python3 -B scripts/check_grn_alignment_counts.py --output /tmp/grn-alignment-counts.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50827778603)
at `86ed643e86dec85f7c914495d26867ddac1721e8`
produced [result.json](result.json). The restored
capsule and result matched the logged SHA256.
