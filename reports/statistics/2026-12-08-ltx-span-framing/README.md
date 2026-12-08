# Compact static-shape return tags

This capsule strengthens the framing control in the
[existing deferred-return study](../../2026-12-08-ltx-deferred-return.md).
It reuses the [published parent payloads and queue helper](../2026-12-08-ltx-deferred-return/README.md)
without generating products, model weights, captures or output tensors.
The original eight-byte-header curves remain unchanged.

[Index](index.json) records compressed and decoded hashes for the complete
profile and audit. [Evidence](evidence.json) identifies original source commits,
parent hashes, reused source hashes, new prototypes and successful-job resource
measurements. All2,880 configurations, including unfavorable controls, remain
in the compressed profile; no selected-case-only export is used.

## Sources and reproduction

- [Shape-derived codec](source/span_tag_private_20261208.py): static domains,
  canonical prefix/direct representation and padding/domain rejection.
- [Profile](source/profile-ltx-span-framing-20261208.py): reads parent gzip
  payloads directly, verifies packet roundtrips and reuses the original queue
  model with the shorter header.
- [Audit](source/audit-ltx-span-framing-20261208.py): independent binary-string
  parsing, exhaustive tag domains, complete program/aggregate checks and
  sampled full queue traces with mutation rejection.

From the experiments repository root, use the pinned Python environment and
put `scripts` and this capsule's `source` directory on `PYTHONPATH`. Execute the
profile and then the audit. They create their recorded `results` directories
and require those destinations to be absent. The existing parent capsule and
its `source` directory must remain present. Resource limits used here were
3GiB maximum,2560MiB high threshold, no swap and two CPU equivalents; enforce
comparable limits when reproducing. Hardware clocks and energy are not measured.

## Interpretation

The sampled shapes need12/14 used bits, stored as two bytes, within one
separately drained command epoch. Larger domains or concurrent command epochs
need a corresponding format/epoch contract. The singleton and non-power-of-two
domains are codec controls, not additional neural-network samples.

All44,834 actual variable packets decode to the original intervals. Compact
framing shortens864 schedules and leaves2,016 unchanged. It removes the
shift4 loss against raw returns in the representative narrow-control-link
case. Full FP32 near-core retention still has the strongest comparison there.
Arithmetic, payloads, array work and source quantization are unchanged.
