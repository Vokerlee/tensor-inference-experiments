# Exact recoding on archived Wan source windows

The [earlier bounds replay](../2026-12-21-wan-horizontal-scale-bounds/README.md)
uses two distinct Wan clips, calls 60 and 94, and exact
BF16 source patches. Reuse its nine spatial Winograd
plane inputs for one output corner. For each of the
4,608 plane groups of 128 channels, round once to
nearest even with the canonical covering power-of-two
step and symmetric signed codes of magnitude at most
127. Determine the full exact recoding interval and
verify the two endpoints by reconstructing all codes.
The exponent floor is the unit of the BF16 lattice.

Compare the four pair supports
`(0,1), (3,4), (6,7), (2,5)` in row-major order of
the nine planes. The four pairs are disjoint, so
a corner passes exactly when each pair passes.
A hypothetical exponent-gap budget of zero, one,
two or three trades stricter matching for more
coverage. It does not model any specific prepared
weight tensors. Compare canonical exponents,
unrestricted supported exponents for all-zero code
blocks alone, and all exact recodings of nonzero
blocks too. The last case measures compatibility
before charging any recoding or physical service.

| Maximum gap in exponent units | Compatible pairs / 2,048 | All four pairs compatible / 512 | All four with nonzero source / 480 |
|---:|---:|---:|---:|
| 0 | 777 | 51 | 19 |
| 1 | 1,744 | 266 | 234 |
| 2 | 1,977 | 441 | 409 |
| 3 | 2,040 | 504 | 472 |

All three methods give the same pass sets.
All 4,320 nonzero code blocks have at least one
odd code and no supported finer exponent. The
288 zero planes come from 32 all-zero source
groups, so no tested pair has one exclusively
zero member that would rescue a mismatched gap.
Observations share inputs and are not independent.
This source replay shows no gain from exact
block recoding. It does not measure rounding
error against BF16, logits or decoded video,
or show that a gap of three is physically
supported. It uses no new weights and does not
execute a spatial-convolution layer.

```sh
python3 -B scripts/check_wan_scale_recoding.py --output /tmp/wan-scale-recoding.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50817910429)
at `919a30e5e82b1b91d26b94ac8b4092b729e848f4`
produced [result.json](result.json). The digest
of the restored payload matched the logged result.
