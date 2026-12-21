# Step-four phase in the scaled integer Winograd basis

The [one-bit result for step two](../2026-12-21-winograd-joint-phase/README.md)
uses the residue constraints of an exact
integer input transform and a weight
transform scaled by two on both axes.
This control keeps those transforms
and chooses the reference that rounds
each plane separately to a multiple
of four with nearest-even ties.
The eleven unrounded paired returns
and the inverse are the same.

For a fixed set of eleven paired
returns, the possible shifts have
one coupled middle phase modulo
two and four independent phase
directions in multiples of four.
Modulo the rounding period eight,
this yields 64 distinct phase vectors.
The test builds every shift directly
from raw integer impulses under
one fixed filter bank and verifies
that all eleven exact returns are
unchanged.

A second fixed set of raw impulse
terms gives a witness at these
same filter positions. Across
the 64 phase shifts, the rounded
output tiles are all different
for that witness. The preserved
input recipe uses 53 channels
before zero padding and raw
values within the signed four-bit
range. Thus six bits are necessary
even to recover the rounded tile,
when the eleven exact returns
are already available. This
is an attainable finite lower
bound rather than a count of
unreachable independent plane
variables.

The decoder reconstructs the
phase of the middle plane of
every triple modulo eight.
In plus-return issue order,
it reads tags of widths
`1, 2, 1, 1, 1`.
The other low bits follow
from the paired values and
the integer transform lattice.
All fields fit the same
numeric binary32 return for
the declared symmetric byte
product bound at K256. This
retains the separately rounded
reference on the four constructed
C128/N128 tiles and on every
shift of the saved witness.

This run validates numeric
representability and decoding.
It does not check physical
mid-K visibility, latency of
modulo-eight field reconstruction,
or time for carrying phases
between positive and negative
returns. No network outputs
or device timings are measured.

```sh
python3 -B scripts/check_winograd_phase_step_four.py --output /tmp/winograd-phase-step-four.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50833813924)
at `a62b9539b5b01fbc322bdb23fa6abd11460b7601`
produced [result.json](result.json). The restored
capsule matched its SHA256.
