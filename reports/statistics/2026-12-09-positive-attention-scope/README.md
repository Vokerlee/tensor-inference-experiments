# Saved SANA positive-attention scope

`evidence.zip` contains both result versions, deduplicated executed sources and
original resource receipts: 26,509 bytes, 15 members. SHA-256:
`661ea179f5c2d71eae9575e1b8f06989ce7d0827322a6ea55078e107578d7b7a`.

The first version uses Linear calls as a denominator. The second additionally
counts recorded dense 1×1 convolution projections. All original counts remain
unchanged. An intermediate syntax failure occurred before numerical execution;
its source/log are retained rather than represented as a successful run.

The three original profiles are already tracked and referenced by hash in
`manifest.json`; no models, weights or activation arrays are duplicated.
Run the independent standard-library audit from the repository root:

```sh
python3 reports/statistics/2026-12-09-positive-attention-scope/audit.py
```

This verifies both versions against the source profiles, padded issue counts,
normalizer-channel inclusion and conditional energy-price identities. These
are neither measured hardware transactions nor neural quality results.
