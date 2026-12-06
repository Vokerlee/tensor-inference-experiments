# Direct coordinate-row streaming

The [complete report](raw-coordinate-stream-20261206/report.json.gz) checks all48
frozen operator cases and17891328 INT8 values/FP32 steps against the previously
audited direct-rematerialized raw frontend. There are1216 coordinate blocks over
304 K-group/column combinations. In this source version, the legacy `columns`
field counts checked coordinate-block records when preparation is a stream.

The producer owns at most2048B FP32 scratch plus256B reused INT8 row storage
and one current FP32 scale. Consume each read-only code view before advancing.
Caller-owned source, downstream per-row scale lifetime and backpressure remain
additional obligations. A conservative consumer can retain4*M scale bytes until
the current coordinate's results return; the helper does not establish a4B
whole-backend metadata bound.

No new neural outputs/products are generated. Identical codes/steps hand off to
old output evidence. Clean/public source fc36c132, successful bounded process
state/log and compact hashes/counters are retained as immutable hardlinks.
This verifies arithmetic/state, not frontend rate, banks or energy.
