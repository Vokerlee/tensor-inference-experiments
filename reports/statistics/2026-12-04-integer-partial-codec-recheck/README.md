# Direct replay from the archived integer partials

Public source `c1959a2d` reads the earlier capsule's compressed parent report
and arrays directly. No large restoration, checkpoint or model execution is
needed. All 24 call/rounding records, packed hashes, width counts, exponents
and totals agree with the original replay. FP32 partial/rescale/ordered sums
and BF16 bias stores retain their exact bytes.

The small configuration record is extracted from the hash-matched original
native capture. It describes the origin of sampled data, not a new complete
model run. The old capsule remains immutable.

```sh
.venv/bin/python scripts/probe_integer_partial_codec.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --output results/reproduced-partial-codec
```
