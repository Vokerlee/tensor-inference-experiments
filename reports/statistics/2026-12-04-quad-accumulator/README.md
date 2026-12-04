# Exact recurrent accumulator slabs

A complete 48-case experiment and independent audit reuse
[the sampled integer-partial parent](../2026-12-04-integer-partial-codec/README.md).
There are 24 original cases and 24 synthetic nonbinary-rescale stress cases.
No model/checkpoint download or new inference was performed.

Every prefix is reconstructed from the actually stored old FP32 state and
updated in the original addition order. Per-case arrays retain modes, read
and write words, control access counts, binary grid exponents, final FP32
values, final physical bank words and control records. Reports retain hashes
of every ordered prefix. The independent audit recomputes classifications
and prefixes, concatenates lane bytes independently, preserves stale fourth
words and verifies all traffic and stronger-baseline counts.

Producer: `3906f91e0f65f8aec08d72ca3663ee447ce2596c`.
Independent auditor: `a0f14bbfbd6afd922dc3b1e537d1ddc030629979`.
These are public source revisions, with exact script hashes in the reports.

```sh
.venv/bin/python scripts/probe_quad_accumulator.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --output results/reproduced-quad-accumulator
.venv/bin/python scripts/audit_quad_accumulator.py \
    --parent reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --evidence results/reproduced-quad-accumulator \
    --output results/reproduced-quad-audit
```

The 16/64/512-byte metadata-access alternatives are assumptions, not measured
SRAM ports. Data capacity remains FP32-sized plus control. Four selected rows
form candidate slabs; they are not a full hardware producer trace. Bit
preservation is relative to the retained quantized arithmetic, not proof
that its operand quantization preserves full-network quality. Near-core
retention without SRAM feedback remains an explicit stronger alternative.
