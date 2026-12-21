# Signed group observations at the archived GRN precision boundary

Use the same 36 ConvNeXt rows, reconstructed W8 weights,
constant offset, and exact-real reference as the
[packet-mask comparison](../2026-12-21-grn-packet-masks/README.md).
Only the four original precision actions are compared. The first
K256 group can be issued as two wide packets or one INT8 packet.
The final K128 group occupies one issue in either mode.
The allowed relative projection errors are 1/64, 1/128 and 1/256.
The exact oracle reduces the 108 reference issues to 80, 94
and 108, respectively.

Fix three source observers independently of the captured rows:

- Norm-only, using the joint source Gram summaries without
  observing any direction.
- Six sums with all positive signs on the six 64-lane groups.
- Six signed sums, each using the signs of the output weight
  row with greatest squared weight norm in that 64-lane group.

Each signed direction is divided by eight. The directions
therefore form an orthonormal basis for their observed
subspace. Both activation and quantization residual are
observed. The replay evaluates the relative certificate
with the exact observed quadratic term, certified complementary
eigenvalue bounds, exact cross support enclosed from above,
and the actual affine offset. A control gives the
numerator-only certificate the exact reference norm. A
diagnostic omits the cross terms, which is not a generally
valid certificate.

All three observers require all 108 issues at each tested
tolerance, even with the exact reference norm. At 1/64,
49 issue-saving row-and-action pairs pass the exact receiver
comparison. There are 25 at 1/128 and none at 1/256. These
counts can include two distinct actions for a given row.
For each of those 74 exact passes, every observer fails
even the following necessary test for the *numerator-only
orientation relaxation*. The known output energy plus the
unobserved source energy times a Rayleigh-quotient lower
bound on the complementary maximum eigenvalue exceeds the
true output error budget. The maximum over orientations is
at least this quantity: align the residual complement
with the eigenvalue witness and choose its sign to make
the cross term nonnegative. Thus tightening only the
spectral upper bound or providing the denominator cannot
make that numerator-only relaxation accept these cases.
An observer of the actual residual direction or a rigorously
smaller reachable set can change the result. No false
acceptances were observed for the unsafe diagnostic, which
also accepted no issue-saving actions.

The complementary spectral upper bound is the smaller of
the positive semidefinite trace and the maximum absolute
row sum of the adjusted output Gram matrix. A power-vector
Rayleigh quotient induces the lower bound. All static
matrices and observed statistics are computed using exact
integer or rational arithmetic. Square roots used in the
upper bound are rounded outward and every safe bound is
checked against the exact row-and-action comparison. The
witness on the relaxed fiber should not be read as a
reachable failure under the original quantizer.

This comparison makes observations and statically prepared
parameters free, so it only tests the numerical usefulness
of these inexpensive group directions. It neither profiles
hardware nor measures downstream model quality. It rules
out adding these specific sums as a robust controller for
this captured precision frontier, not all directional probes.

```sh
python3 -B scripts/check_grn_signed_directions.py --output /tmp/grn-signed-directions.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50848998844)
at `62fe5d19dde3779c044e31d53d2aeb979e65db5c` produced
[result.json](result.json). The restored capsule and result
matched their recorded SHA256 values.
