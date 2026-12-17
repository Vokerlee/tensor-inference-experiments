# Packet-peak and bracket-gap certificates on fractional activation grids

This replay extends [paired activation rounding](../2026-12-17-paired-activation-rounding)
to covering bounds for E4M3FN and E2M1. It keeps all rounded
codes, decoded output errors, observed residual radii and earlier
admissions unchanged. It adds two upper bounds that can be computed
where the code and its neighboring representable value are known.

For a two-coordinate cell with respective gaps a and b, take a ≥ b
and a nonnegative correlation rho by reflecting the second
coordinate when necessary. The pair objective is the squared metric
distance to its chosen corner. Its exact worst case is found at
a vertex of one of the four corner Voronoi polygons. In the case
b ≥ rho a the active interior vertices give the covering value

```text
(a*a + b*b - 2*rho*a*b) / (4*(1-rho*rho)).
```

If b < rho a those vertices leave the cell. The two candidate
maxima on the long boundary give the square of the larger of

```text
b / (2*rho)
(a*a + b*b - 2*rho*a*b) / (2*(a-rho*b)).
```

Either branch is at most a² / [2(1 + rho)]. The largest possible
packet gap therefore gives a simple coarser radius using only
the existing common scale and a bound on the peak. The tighter
version uses each lane's bracket gap, without measuring its
position inside that bracket. Adjacent gaps differ by powers
of two. For a finite codebook, pair covering coefficients can
be tabulated by the gap exponent difference and prepared metric
coefficient. The replay evaluates the same formula directly,
leaving fixed-point table representation and service cost open.

In the 48 N128 GEMM E4M3FN rows, at relative RMS tolerance 1/16,
the packet-peak estimate certifies zero rows. The bracket-gap
estimate certifies 25 with scalar nearest rounding and its plain
metric, 26 with nearest rounding and the prepared paired metric,
and 33 with paired rounding and that metric. The paired
bracket bound on squared preactivation error is 1.9% of the
paired packet-peak bound at the median. In the E2M1 rows the
corresponding median is 10.3%, but neither estimate certifies
a case at the tested thresholds. The narrower estimate alone
does not make the most aggressive format usable in this fixture.

This test uses the candidate norm computed from the emitted
result. Computing the source-side radius does not require the
matrix result. An admission before issuing the candidate needs
a separate signal-energy floor, which has its own cost. Bracket
gaps are properties of the proposed encoded operand. This check
uses no reference output to set the error radius.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50065249829)
checks 84,435 exact quantizer or grid controls and 624 format
rows. Its [archive index](index.json) records the source snapshot
and the comparison against the earlier replay. This verifies
decoded numerical contracts; timeliness and energy of the
metadata paths remain separate.
