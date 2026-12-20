# GRN/FC2 format choice with a charged record port

The [fixed-format GRN tail experiment](../2026-12-20-grn-fixed-format-tail/README.md)
compares early projected records at the same error budget. It permits
two pre-certified FP32 pairs in a 73-tick window when matrix context
switching is free. This control asks which gain remains when the
records have to occupy whole lines and pass through shared storage.

## Keep the certified rows and price their placement

Reuse the three archived blocks, the fixed and mixed format menu,
the original sampled reciprocal intervals, and each archived
certificate or BF16 refusal. Reproduce the original records from
their reported certificate choices. The pre-tail FC1 schedule stays
as in the [original producer replay](../2026-12-20-grn-shared-producer/README.md).
The first 256 channels are projected into base and slope terms.
The final FC2 uses the remaining channels and merges the projected
record. A raw row follows the original three-issue FC2 route.

Use a 256 B aligned slot per transaction. A raw head uses two
lines. Each projected FP32 pair uses four. A 400 B BF16+INT8 record
uses two lines. Round each live storage object independently. A
wide record takes ownership of the completed projection scratch.
An in-place compact record writes the prefix's slot only after
projection has consumed the raw prefix and the certificate has
accepted. The rejected route keeps its original prefix. The
disjoint-copy comparison keeps the original slot, wide scratch and
new destination live during encoding. Retain the committed record
through the post-FC2 merge read. Track source and normalized scratch
and output reservations in the same live accounting.

In the paid case, one shared striped port serves at most one line
per tick. Projection reads the raw prefix twice and writes its
rounded pair. The compact path reads that pair and stores its chosen
record. The final normalizer reads either the raw head and tail or
the tail alone. The projected path reads its retained record for
the merge. Serialize access in the existing dispatcher order.
A dependent matrix or vector action waits for its reads and holds
its reservation through its writes. This is a conservative physical
service model for the tail. It allows line renaming and uses a
single full-width group, so it abstracts a bank-address mapping,
fragmentation, and control logic. The pre-tail ingress service,
normalized working storage, and external result drain otherwise
keep the published accounting.

A launch guard uses the fixed recipe's upper write size, the known
ready time of the reciprocal, and the port reservation already
issued. It has no advance knowledge of success on the current
row. The pre-certified FP32 control retains its prior grant. Run
with and without port charges and at both matrix switch prices.
The 19-tick interval cannot admit even the 34-tick uncharged FP32
action. Verify this using raw, compact and wide controls.

## Results

The table gives final model ticks and peak live reserved bytes for
the 73-tick interval with free matrix switching. A pair of values is
ordered as ticks, bytes. The two projection routes use aliasing where
allowed. The same listed recipes give the same numbers on all three
blocks in this profile.

| Route | Aligned placement, uncharged port | Aligned placement, paid port |
| --- | ---: | ---: |
| Raw BF16 | 4,046 / 49,152 | 4,235 / 49,152 |
| One BF16+INT8 | 4,030 / 49,408 | 4,219 / 49,408 |
| Up to two FP32 pairs | 4,014 / 50,432 | 4,221 / 49,920 |
| One BF16+INT8, separate destination | 4,030 / 49,920 | 4,219 / 49,920 |

One wide action takes 34 ticks before accounting for its eight
record lines. Two therefore need at least 84 ticks on this serial
path, even with no switch. Raising capacity to 50,432 B cannot admit
the second at 73 ticks. Once the compact record has been admitted,
using the existing prefix slot saves 512 B relative to the separate
destination. The two alignments leave the same format choice and
first-output time. Relative to the pre-certified wide outcome under
the paid port, reusing the compact slot saves 512 B and two ticks
to both first output and final drain. Raw uses 256 B less than the
compact in-place route and finishes 16 ticks later with free
switching or 24 later with the priced switch. At the 19-tick cut
all compared routes fall back to raw.

At the tested line-aligned capacities from 49,152 to 57,344 B, the
best uniform recipe matches the mixed menu on all three blocks in the
paid model. BF16+INT8 achieves the 4,219-tick result on every block
when its placement fits. The narrower INT8+INT8 can tie on the
first block but fails the certificate on the held blocks, as in
the parent. A larger raw queue leaves the raw timing unchanged under
this fixed dispatcher. The result that matters for layout is reuse
after the last read. A smaller logical packet occupies the same two
lines as the raw head in the BF16+INT8 case. The timing advantage
is below 0.6% over raw and the format menu gives no additional
dynamic advantage in these blocks. The comparisons inherit the
sampled error contract and use modeled service ticks.

## Reproduction

```sh
python3 scripts/grn_aligned_tail.py --output result.json
```

[Results](result.json.gz) include port line counts, first and last
outputs and the components of each observed peak. The
[hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50614309155)
used source snapshot `snapshot/grn-aligned-tail-20261220`.
