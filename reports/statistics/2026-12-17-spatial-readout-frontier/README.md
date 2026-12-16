# Format choice across a vector stage and a matrix readout

The same 3 × 3 convolution is executed as hardware im2col or Winograd.
Both lowerings receive the same two adjacent activation tiles for each
LTX capture and use identical synthetic filters. The study keeps the
two captured inputs and both signed and positive filter families. An
exact dyadic check pairs the spatial reference for both lowerings in
each case.

After spatial reconstruction, a vector stage subtracts a fixed bias and
applies ReLU. The bias is half the reference spatial peak for that
fixture and is held fixed across lowerings and formats. Two alternative
downstream matrix readouts take corresponding coordinates from the
two tiles with weights `(1,1)` or `(1,-1)`. The readouts and the bias
are controlled fixtures. The numerical model uses the finite convolution
arithmetic of the [service replay](../2026-12-17-service-duration-frontier)
and exact arithmetic for the added vector and readout. It compares
maximum absolute error with a reciprocal tolerance times the peak of
the corresponding exact reference, floored at one. Thus the tolerance
accounts for the scale of each observable as well as its absolute error.

## One physical menu for four numerical checks

Each tile keeps the accelerated packet positions from the corresponding
coallocated witness. At those positions, the menu offers BF16, INT8,
symmetric INT4, or E2M1 with power-of-two scale. The menu explores all
16 two-tile choices for each lowering. Its selected formats can differ
between tiles. Both four-bit encodings have the same packing and modeled
service. One four-bit packet occupies 128 B on the modeled packed input
route. It has one K256 matrix issue, the same count as the 256 B INT8
packet. BF16 uses 512 B and two K128 issues. This comparison assumes a
packed feed or an equivalent unpacking interface. It does not assume
K512 issues, an extra matrix port, or native four-bit array support.
Four-bit packets pay one additional tick on the same descriptor FIFO.

Use a 12 KiB shared raw/prepared cap and each lowering's coallocated
bank calendar. The preparation deadlines are common to its 16 choices
at a given descriptor service rate. The banked front end, array and
spatial output are priced by the exact fixed-mask solver. A serial
three-tick suffix represents the ReLU and matrix readout after both
spatial outputs, with independent storage. This charge is held fixed
across readouts and formats. The throughput/quality comparison selects
the least packed LHS bytes, then earliest finish, subject to the all-BF16
deadline and one of four acceptance criteria. Metadata bytes are reported
separately. The 16-way search sees the exact finite errors, so its result
is an oracle for this menu.

## A paired example

For positive filters, LTX-128/9, and zero extra descriptor ticks before
the four-bit charge, the im2col all-BF16 graph deadline is 220 ticks.
At tolerance 1/64 (1.5625%), the following two choices have the same
modeled finish at tick 218:

| Two-tile im2col choice | Packed LHS input | Spatial relative error | After sum | After difference |
| --- | ---: | ---: | ---: | ---: |
| E2M1 + INT8 | 23,296 B | 1.200% | 1.452% | 2.083% |
| INT8 + INT8 | 25,856 B | 0.125% | 0.143% | 0.316% |

The local spatial test and sum both select E2M1 + INT8. The difference
readout needs INT8 + INT8 under the same time and error requirements.
If both readouts are required, INT8 + INT8 is feasible for both and is
optimal in this menu. At the more permissive 1/32 tolerance, the signed
readout effect persists with two four-bit formats. INT4 + E2M1 sends
20,352 bytes and has 3.085% error after the sum and 8.206% after the
difference. The least traffic allowed by the difference is 23,296 bytes.

At tolerance 1/256, positive LTX-128/9 Winograd similarly selects
INT8 + INT8 for the sum (9,984 B) and INT8 + BF16 for the difference
(13,056 B). Both finish at tick 189. Returning to the local spatial
criterion would select INT8 + INT8 here.

## What changes across settings

Each lowering has 40 numerical settings from two captures, two filter
families, two descriptor service rates, and five tolerances. Among the
settings with a feasible choice for both readouts, their optimal format
sets are disjoint in 10 of 40 im2col settings and 6 of 34 Winograd
settings. There are also 19 im2col and 11 Winograd settings where every
spatial-optimal choice fails the difference check, even though a
difference-feasible choice exists. Six other Winograd settings leave both
readouts without a feasible choice in the tested menu and deadline.

The physical effect is independently visible. With zero extra service
for an INT8 descriptor, all 16 choices per lowering meet the all-BF16
deadline. With two extra ticks, five choices meet it for im2col and only
all-BF16 meets it for Winograd. These results condition on the archived
ready times, independent suffix storage, one issue port, and fixed
legal packet positions. The acceptance counts are finite controls,
without task accuracy or measured energy.

The distinction can be derived directly. Let `e` and `f` be the signed
errors of a pair of ReLU outputs. The two readouts see `e+f` and `e-f`.
The pair of equal absolute local errors therefore cannot determine either
readout's error. For a common absolute tolerance across the two readouts,
the worst absolute error at that pair of coordinates is exactly
`max(|e+f|, |e-f|) = |e|+|f|`. A usable interface contract for a known
readout retains dependencies between errors, or supplies a bound for
the required family of readouts. Format feasibility also retains its
physical deadline and storage condition.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49910138122)
preserves every choice's metric at each cut, including infeasible cases,
and the exact timing witnesses. The [archive index](index.json) binds
the inputs and hosted evidence.
