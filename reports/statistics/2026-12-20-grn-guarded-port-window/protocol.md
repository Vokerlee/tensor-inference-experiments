# Forecast a format decision under occupied result-port service

Use the [charged GRN/FC2 service model](../2026-12-20-grn-aligned-tail/README.md)
and its three archived first-row certificates. Freeze 49,408 B of
local live storage, the 73-tick reciprocal window, and the original
0- and 8-tick context switches. The sampled BF16+INT8 recipe accepts
on all three blocks, while INT8+INT8 has both accept and reject
examples. Keep that observed decision separate from the launch table.

A nonpreemptible external reservation on the same shared record
port starts when FC1 releases the last input. It consumes port
service only and allocates no bytes in the GRN arena. The reservation
is an imposed control with known remaining duration. The scalar
still becomes ready after its original interval. Apply the same
reservation to raw, wide and speculative plans. Use both raw
output times as the fallback contract.

At the first possible attempt there are two ticks of vector
preparation before any projection read. Thus with port occupancy
of b ticks, the part of that service on this dependency path
is max(0,b−2). The projection takes 32 matrix ticks plus the switch.
Projection reads and writes take eight ticks. The numerical test
takes six vector ticks plus four record-read ticks. Writing a
certified two-line record costs another two ticks. The compact
attempt must reserve 54 ticks plus the switch and exposed wait
regardless of the unknown decision. The reject path keeps the
raw prefix and needs two less ticks. Predict that a priced launch
can use occupancy through 21 ticks with free switching or 13 with
the paid switch, while the serial guard loses the last two ticks
at each boundary.

Test occupancy one below, at and one above that forecast, besides
the original zero-reservation calibration. Use a shadow launch
without charging the known carried wait in the guard, solely to
audit the actual decision times if launch were permitted. Separate
the pre-reciprocal deadline from first output, final output and
capacity. A guard may be conservative if an overrun still meets
the output contract. Compare equivalent static plans with raw,
a pre-certified wide pair, and every single fixed recipe. Two
attempts cannot fit the window because even two wide pairs
would consume at least 84 ticks before the carry-in. The wide
and BF16 controls get the same service and arena. Any claimed
new admission must improve an attainable point or preserve a
decision margin under these matched comparisons. Numerical
readout costs and ticks remain service-model assumptions.

## Follow-up at the actual outputs

The first run shows that finishing encoding one tick after the
reciprocal can still beat both raw output times. Retain the same
two outcomes and charge the same port reservation. Predict the
latest unconditional launch by the rejection path and hold the
49,408 B cap. If the certificate rejects, the dispatcher skips
the two-line write and reuses the raw row. Projection has also
already paid the matrix switch that the incumbent raw schedule
would pay after the reciprocal. The reject path therefore tolerates
two more busy ticks plus the switch relative to the strict
pre-reciprocal bound, which puts the endpoint cutoff at 23 ticks
in both switch profiles. If either rejection deadline fails at
23 or neither fails at 24, the endpoint rule needs revision.
Check the success path against both endpoints and the strongest
same-menu pre-reciprocal control. This follow-up was set after
the first window result, with fresh gate checks at 23 and 24.
