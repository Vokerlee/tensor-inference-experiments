# Which common offsets can be discarded together?

The [two-way selector](../2026-12-19-activation-tie-routing/README.md)
can need offsets that disappear from the normalized output. This check
varies the number of branches and allows correlated updates after the
choice. It tests a rule for grouping channels before discarding offsets.

At step one each branch has a binary contrast and a common offset in
{−1, 0, 1}. All combinations are possible. Select the greatest contrast,
then greatest offset, then lowest index. Keep every contrast but only
offset differences to a reference within each group. The chosen index is
not supplied to the decoder. Two further binary updates give a vector of
contrast increments U. The same late residual q from 0 to 3 is available
to every candidate.

Let n be the selected final contrast plus q. The normalized score is
f(n) = n² / (9 + n²). Accept up to f(3), reject above f(3 + b) and allow
either answer between, for b in {0, 1, 2}. A single observation must
permit a common allowed answer across all its possible histories.

## Prediction and direct check

A grouping should work exactly when every pair with |Ui − Uj| > b lies
inside one group. For multiple possible tails the condition must hold for
each one since the decoder receives U. Thus grouping follows the connected
components of the union of the required pairs.

[The decoder check](audit.py) enumerates retained observations from raw
prefixes, collects their possible winners and intersects answer sets by
integer comparisons of the normalized scores. It compares feasibility
against the pair rule for every partition, every vector U and every band.

| Branches | Prefixes | Partitions | Safe cases | Unsafe cases | Disagreements |
|---:|---:|---:|---:|---:|---:|
| 2 | 36 | 2 | 46 | 8 | 0 |
| 3 | 216 | 5 | 267 | 138 | 0 |
| 4 | 1,296 | 15 | 1,925 | 1,720 | 0 |

Restricting all common offsets to be identical makes independent groups
safe even for U = (0, …, 0, 2) and b = 0. With full input support the
same grouping fails. Prefix support matters as much as tail support.

These are checks of retained differences at selection. They do not
establish an asymptotic memory bound for arbitrary encoders, occurrence
rates in trained models or a hardware speedup.

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50521017538)
used CPython 3.12.3 and the standard library. Reproduce the [counts](counts.json)
from this directory with `python3 audit.py | cmp - counts.json`.
