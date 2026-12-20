# Fixed and adaptive format choice inside the paid GRN tail

[Late ConvNeXt admission](../2026-12-19-convnext-late-admission/README.md)
found an optimistic E4M3 opportunity with artificially spaced issues on
a K768 FC2 and an imposed RMS receiver. This comparison tests the
service mechanism on the separate K384 GRN/FC2 cut. It uses that cut's
own weights, row operands, reciprocal interval and error certificate.
The K768 eligibility labels and assumed issue gaps are outside the replay.

## Common prefix and controls

Use the [shared producer replay](../2026-12-20-grn-shared-producer/README.md)
including FC1, activation and norm-update service, the original one-pair
scratch, normalization, FC2 and vector merge. Reconstruct the numerical
record for the first two available rows of each archived 63-row cohort.
Charge preparation and the four projection issues before a projected
pair can use its chosen representation. The same FC1 prefix and these
projection operations precede the representation choice. The prefix
arithmetic and downstream error budget remain those of the GRN replay.
A failed compact certificate retains the original BF16 data.

Compare raw BF16, the strong pre-certified FP32 pair, the previously
priced six-format choice and each uniform single-format recipe.
A single-format recipe tests one specified representation and pays a
six-tick vector evaluation under the previous work model. The six-format
choice takes 31 ticks. Test the first one or two attempts in the published
row order. For an optimistic upper reference, grant the best recipe for
each of the two attempts in advance, with the same physical capacity and
work for preparing and checking its format. This grants more information
than a post-projection decision and cannot establish implementability.

Run at the two [published reciprocal intervals](../2026-12-20-grn-root-service-bound/README.md)
and shared-array switch costs. Apply the same live accounting as the
original replay. Use the existing 57,344 B cap and three tighter cuts
at 49,408 B, 49,664 B and 50,176 B, the previously reported peak
thresholds for one compact, one wide and two wide records. Reproduce the
archived completion and live peaks of the wide and six-format controls
at the original cap. Exclude an overflowing trace. The experiment
compares the existing dispatch and finite recipe menu with aggregate
live accounting.

## Results

The per-block uniform recipe matches the forward-informed mixed menu
in all 48 block and service cases. The winning recipes are stable by
timing class.

| Reciprocal window | Shared switch | Arena | Raw BF16 | Best tested common recipe | Finish |
| ---: | ---: | ---: | ---: | --- | ---: |
| 73 ticks | 0 | 49,408 or 49,664 B | 4,046 | One BF16+INT8 pair | 4,030 |
| 73 ticks | 0 | At least 50,176 B | 4,046 | Two certified FP32 pairs | 4,014 |
| 73 ticks | 8 | All tested caps | 4,054 | One BF16+INT8 pair | 4,030 |
| 19 ticks | 0 or 8 | All tested caps | 3,992 or 4,000 | Raw BF16 | 3,992 or 4,000 |

At block 0, the 288 B INT8+INT8 record and the 400 B BF16+INT8
record give the same finish and arena peak. The smaller payload
is selected by the enumerated order when the other criteria
tie. Freezing that INT8+INT8 recipe on blocks 1 and 2 falls
back, finishing at tick 4,046 in the affected cases. The
BF16+INT8 recipe already ties on block 0 and reaches tick 4,030
across the three blocks. This wider tied recipe is a retrospective
transfer check, and the admission test still runs on each attempted
row. The more aggressive format loses certification on the held
rows without buying any peak storage on the selection block.

Trying one format instead of six removes 25 modeled vector ticks
for the same admitted row. Both implementations have the same finish,
because the removed work was inside the reciprocal window. At the
priced switch the single compact attempt takes 48 of the 73 ticks,
leaving 25 beyond its declared cost. Two compact attempts require
80 ticks even without a switch, and one wide plus one compact
requires 74. At 19 ticks even the 34-tick wide attempt cannot
start. The earliest service deadlines and the transient pair
occupancy explain the remaining choices. This compares a fixed
menu and shared-array dispatch on a sampled GRN/FC2 cut. It
provides no end-to-end network timing or measured observer cost.

## Reproduction

```sh
python3 scripts/grn_fixed_format_tail.py --block 0 --output result-block-0.json
```

Repeat for blocks 1 and 2.

The [results](result.json.gz) include formats and the frozen
recipe comparisons. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50609125940)
ran all three cases at `snapshot/grn-fixed-format-tail-20261220`.
