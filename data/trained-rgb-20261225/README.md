# Does the last SDXL projection distinguish the groups?

## Frozen prediction

[The BF16 construction](../../reports/statistics/2026-12-25-late-group-replay/README.md)
had designed coefficients. Before examining the parameters test whether
the archived trained suffix forces more early information than 48 bits per
site on the same half-image interface. Preserve the final BF16 RGB tensor
exactly. Compare the certified number of bits for the variable sites with
48 times **all** early sites. The primary condition is FP32 reduction
of height at most 11 with the two following activation roundings. Failure
of a sufficient test does not establish a compression algorithm.

## One transfer and controls

Use only the last normalization and convolution parameters at the
[archived revision](../../reports/statistics/2026-12-01-decoder-source-consumers/README.md).
Convert FP32 coefficients to BF16, apply exact GroupNorm affine arithmetic
and round to BF16, then SiLU rounded to BF16. Prefix words are
(v, −v, w, −w) independently per group and site. Vary only a 510 by 1022 rectangle per group,
removing the first two rows and columns in its chosen scan direction. Use the four
corner orientations individually, taking one orientation per group with
a maximal mutually separated input alphabet.

Two legal continuations vary the selected group's constant suffix value
among −4, −2, −1, 0, 1, 2 and 4. Set other groups independently to
mixtures of −16 and 16 in steps of 1/64. A sufficient interval test
accounts for unknown neighbors, context spacing and accumulation
rounding. Compare the same proof with a fixed zero background,
opposite probes of equal variance, a serial-depth error bound, and
an explicit clipped and rounded 8-bit RGB interface. Report all controls
regardless of outcome. Do not select another checkpoint or retune
the sign alphabet if the threshold fails.

The legal inputs are at the last normalization. No statement about
reachability from latent inputs, probability, perception or latency
follows. Only SHA-256 digests, certificate witnesses and aggregate
statistics are recorded. The workflow refuses a full checkpoint
response. It needs the safetensors header and 14860 parameter bytes.
