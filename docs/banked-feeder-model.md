# Conditional convolution bank-read model

`banked_feeder.py` models one word per bank per read phase and a separate
aggregate read bus. It constructs a whole-window reordering witness and
also counts phases for fixed bus-sized reduction chunks. Bank addresses
are independent. Repacking requires a buffer and routing; neither the
witness nor the lower bound is a complete array-feeding schedule.

The layouts are linear interleaving, fixed spatial skew `(1, 3, 9)`, and
kernel-dependent skew `(1, kx, kx*ky)`. Rows are padded to whole bank groups.
Kernel-dependent banking and packing-aware configuration are existing
[buffer-addressing disclosure](https://patents.google.com/patent/EP4030302A1/en).
Also compare with [overlap-column stream reuse](https://doi.org/10.1587/elex.23.20260460),
whose local reconstruction reduces stream payload without removing its MACs.
This tool implements addressing baselines, without claiming their novelty.

Use the existing pinned decoder geometry reports:

```sh
.venv/bin/python scripts/profile_banked_feeder.py \
    reports/statistics/2026-11-30-decoder-geometry/*-decoder-meta-20261130-clean.json.gz \
    --output results/banked-feeder
```

The output preserves every operator/configuration, source hashes and both
phase sums. One sum reads each full window once; the other repeats it for
each output-channel panel of 128. They expose two reuse assumptions, not
measured traffic. All windows include every kernel tap; padding boundaries,
overlap reuse, concurrent writes and other operators are excluded.

Each bank word is 16 bits. Packing 1/2/4 values per word describes
BF16/eight-bit/four-bit payload capacity only. The bus stays 256 bytes,
even with 256 banks. Four-bit array execution is an unconfirmed mode.
No code conversion, quantization quality, scales, continuation bits,
source ownership, 512-row residency or lane-routing cost is included.

A fraction of convolution MACs affected by bank conflicts is a geometry
coverage statistic. It is not a fraction of energy saved. Decoder-only
MACs also exclude the denoiser/text encoder. A useful next hardware model
must add actual ports, bank mapping, packing/metadata and a shared producer/
consumer schedule before making a latency or energy claim.


Independently audit the saved counts and geometry denominator:

```sh
.venv/bin/python scripts/audit_banked_feeder.py \
    --report results/banked-feeder/report.json \
    --profiles reports/statistics/2026-11-30-decoder-geometry/*-decoder-meta-20261130-clean.json.gz \
    --output results/banked-feeder-audit
```

The auditor imports neither producer nor tensor libraries. It reconstructs
bank histograms as complete channel rounds plus rotated remainder intervals,
checks fixed-chunk counts, every source hash, MAC denominator and summary.
Schedule witnesses are tested separately; this audit does not replay physical
bank routing or validate a shared read/write schedule.

At fixed packing, all layouts request the same number of payload words.
Fewer bank-conflict phases do not themselves remove SRAM reads. Any energy
benefit from shorter stalls must be weighed against bank control/routing;
this report does not quantify either effect.
