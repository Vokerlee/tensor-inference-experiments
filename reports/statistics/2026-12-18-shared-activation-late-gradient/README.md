# Saved activation for a genuinely different late GEMM

Use 48 exact-BF16 source rows and the same learned ConvNeXt V2
FC2 panel as the previous observer studies. No versioned native
backward trace was identified in the experiment registry. Use the
declared masked quadratic loss `L = sum(i in S) ||Y_i||²/2`,
where `Y = XW + b`, so the late incoming gradient on a selected
row is its exact forward output. Six rotated 16-row supports and
one dense support define the possible late queries. The support
is unavailable when activation records are committed. This is a
controlled gradient fixture using real learned operands, not a
claim about a native loss or a training trajectory.

Save contiguous four-row groups in exact BF16 or K256-scaled
INT8. Set two or four exact groups, then compare fixed prefix,
largest input residual, and largest product of input residual
and already computed output norm. Each online policy retains
the highest fixed number of seen scores, demotes an exact group
when needed and can never promote a previously compressed group.
Exact ranking of residual energy times gradient energy uses the
learned output without a new matrix product. The output score
is a proxy, with the same late-support information as the other
online policies. Its actual work includes previous forward
computation common to all routes, candidate residual/statistic
work, and any repacking after a demotion.

The strong software controls enumerate every allowed subset
with full information about sampled operands and the declared
query family, either before the actual support is disclosed or
with that support known. They can retain fewer exact groups within
the same quota because preserving an exact group can remove an
error that previously canceled another. A separate software control
optimizes coupled error when both paths use the reconstruction. A route that actually waits to
learn the mask without upstream recomputation must reserve
the original rows until disclosure. Price its raw peak separately.
For the same software placements, compute the minimum number of
early hint values that make every late query safe, using exact
set cover over the seven supports. Compare this ideal hint with
one concrete bit announcing whether the support includes group 0.
A hint must arrive before raw state is irreversibly released.
Use fixed INT8 and exact BF16 as additional endpoints. The
backward quantity is relative Frobenius error in the actual
weight-gradient product for each declared loss, using the
exact forward output. Also report what changes when the forward
uses the compressed activations and therefore changes the
incoming gradient. In that case compute both effects exactly
in the declared real fixed-lattice arithmetic.

We price one complete raw/encoded group during an out-of-place
transition and track peak occupied bytes through online admission
and demotion. Shared weights, the gradient input and the readout
accumulator are common and outside the activation pool. This
analytical pool model does not measure overlap, bank timing,
upstream recomputation or physical target throughput.
