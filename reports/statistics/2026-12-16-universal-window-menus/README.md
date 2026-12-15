# Universal rounding window menus

A controller may round an entire scope down, round it up with exact values
unchanged, or select a common interval of allowed residuals that contains
zero. This verification checks the smallest fixed menu of crossing offsets
that preserves admission for every scope drawn from each finite source
alphabet. Each value may select either adjacent output code independently.

The audit tests every boundary and representative interior offset. At each
offset it collects every compatible source value in one scope. Every subset
of that scope can use its solution, so checking these maximal scopes covers
all multisets in the protocol, including repetitions. For minimality, each
counterexample scope rules out both same-side branches and has a set of valid
crossing offsets disjoint from every other counterexample for that case.

| Check | Result |
| --- | ---: |
| Phase-alphabet and budget cases | 30 |
| Window representatives checked | 2,010 |
| Disjoint forcing scopes across all cases | 435 |
| Exact BF16 words checked against adjacent E4 codes | 128 |
| Invalid menu changes rejected | 3 |

| Residual span budget | Critical gap | Minimum crossing menu size |
| ---: | ---: | ---: |
| 7/8 | 1 | 13 |
| 15/16 | 1 | 6 |
| 1 | 2 | 7 |

At the second budget every regular phase in the critical cell can use an
endpoint at each integral offset. The larger gap cells then determine the
remaining obligations. At the third budget the critical gap changes and
the integer phase constraints return. An explicit control rejects reusing
the six-offset menu from the second budget at the third budget.

This is a finite exact numerical verification on hosted CPU. It measures
controller expressiveness for the source alphabets and branches in the
protocol. Physical encoding cost, accelerator runtime, and model quality
would require additional evidence.

The [verification record](index.json) binds the source and attachments to
the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49671399010).
