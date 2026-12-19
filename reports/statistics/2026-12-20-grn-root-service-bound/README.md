# A service lower bound for the ConvNeXt GRN reciprocal interval

The [archived FC1 and GRN/FC2 service comparison](../2026-12-20-grn-shared-producer/README.md)
tests two ways to place early projection. This audit applies the same
experimental criterion used in the [SANA DMA comparison](../2026-12-20-sana-retained-qkv/README.md):
compare a feasible reference with a floor on a candidate even when its
remaining tasks may overlap. In ConvNeXt the constraining part is the
reciprocal dependency and a single normalization scratch, instead of
the byte inventory of one port. The inputs are the 450 archived
calendars from three captured blocks. No new activations or model
outputs are generated.

## Service check

The earliest FC1 source finish follows from three issues and the
serial GELU and norm-update service per row on the producer scratch.
The denominator depends on this finish and the prefix root deadline.
The audit derives both earliest times from the declared resources,
with no case completion as an input to that calculation.

A normal raw row occupies the single scratch through three vector
ticks and three matrix issues, for 27 ticks. A row with a prepared
pair uses two vector ticks, one issue and a merge tick, for 11.
Normalized rows cannot overlap each other on this scratch. The
last row also pays four return ticks. With the denominator ready
at tick (t), and (m) successfully projected rows out of (n),
the pre-switch completion floor is therefore (t+27(n-m)+11m+4).
The zero-projection shared case adds the declared FC1-to-FC2
switch. The check grants zero additional switch cost otherwise.

In the tail-only policy, preparation is allowed only after the
last FC1 activation. The single prepared-state slot serializes
preparation, four issues and any encoding. One compact attempt
requires 65 ticks and one pre-certified wide pair needs 34.
The first attempt also pays the declared switch when the array
is shared. Dividing the remaining reciprocal interval by the
attempt cost bounds how many rows could finish early. The check
grants all attempts successful numerical admission and uses
the earlier operand certificate under its original assumptions.

## Comparison

| Roots per tick | First switch | Root interval | Compact capacity | Wide capacity |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 ticks | 73 ticks | 1 | 2 |
| 2 | 8 ticks | 73 ticks | 1 | 1 |
| 8 | 0 or 8 ticks | 19 ticks | 0 | 0 |

The table shows capacity before imposing the per-case attempt limit.
The pre-schedule floor matches all 324 evaluated tail-only
calendars. In 180 of those configurations the capacity is zero,
including the zero-attempt controls. The 19-tick case cannot use
either representation early regardless of reserve within the
declared single-scratch service. At 73 ticks with free switching,
two wide rows save 32 ticks over 4,046 for the raw route. Adding
eight switch ticks cuts the wide capacity to one.

All 108 nonzero-budget prefix cases have a floor above their
best matched raw control when the observed denominator time and
encoded-row count are held fixed. This rules out retiming only
the downstream suffix of those calendars. Forecasting another
prefix schedule would require bounding its effect on the time
when FC1 and the denominator finish. The audit gives no general
exclusion for additional scratch, independent FC1 ingress,
different issue service or a differently scheduled root computation.

## Reproduction

```sh
python3 scripts/grn_root_service_bound.py --output /tmp/grn-root-bound.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50553614691)
and [complete per-case bounds](result.json).
