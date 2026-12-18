# Address observations and equal-code convolution families

The [earlier replay](../2026-12-18-overlap-rounding-support)
found physical inputs with identical low-precision codes and
different full errors. This replay measures the best reduction
in that ambiguity from a limited number of address observations
under explicit release times and service capacities. An observation
can distinguish two otherwise indistinguishable operands with no
change to the declared convolution, padding or receiver.

## Matched families

The 12 Wan regions are the same adjacent two-tile spans, with
two shared source frames, matched trained decoded W8 filters
and N128 output. Rounding uses 4, 6 or 8-bit symmetric codes
with dyadic packet steps. FP64 contractions omit bias. The
readout is output channel 0 of the same raw linear temporal
contrast over four frames. The scope of the exact interval is
this scalar, before nonlinear vector operators.

For each spatial tap, group channel trajectories by an equal
code signature. One family uses the direct implicit im2col
signature, one uses the Winograd signature, and one requires
both. Pair adjacent channel addresses within each class.
A swap changes the raw input consistently in all its physical
occurrences while preserving every declared ordered code.
Exhausting either sign of the individual swap effects yields
the exact upper and lower errors in that disjoint-swap family.
The replay independently reconstructs the extremal inputs and
checks the preserved codes for each family.

The exact same-input observation set shrinks when an additional
ordered representation is known. The replay builds different
disjoint swap families for the three representations, so their
observed width ratios concern these families.

## Exact oracle and a fixed address policy

Let the signed change due to the independent swap $i$ be
$\delta_i$. The unresolved width is the sum of $|\delta_i|$
for swaps whose orientation remains unknown. Observing an
address where the two trajectories differ resolves that swap
if the two alternatives are already known. Hence an oracle
weighted by $|\delta_i|$ has an exact upper bound on removed
width for this observation model.

A raw-sample request can be served in any frame where the pair
differs. A plane request can be served when all raw samples needed
for a differing transformed plane have arrived, assuming no
transform latency. A phase supports up to 1, 4, 16 or 64 reads.
Matched sets are the independent sets of a transversal matroid.
Greedy addition in descending weight with an augmenting-path
assignment gives the exact maximum weight for each total budget
under the same availability constraints. A retained-store control
instead keeps all eligible reads available and ignores per-phase
capacity. The supporting greedy theorem is standard. [Edmonds,
1971](https://deltadbu.github.io/UCAS_algorithm_course/Lectures/Edmonds1971.pdf)

The fixed raw-address control selects ranks once from the absolute
coefficients of the specified receiver at each frame. It reads
the top addresses regardless of the live codes and receives no
oracle access to the differences between the trajectories. The
effective weight removal of those addresses is evaluated against
the known witness family. This does not constitute a complete
runtime observer or safety certificate.

## Observed bounds

The table gives medians over regions with nonzero witness width.
The final six raw phases each permit 16 reads and there is no
tighter total budget. Both the fixed and optimal schedules use
that same per-phase limit. A final total of 16 reads with ideal
retention is a different control.

| Bits | Family | Regions | Initial scalar width | Removed by static raw addresses | Removed by raw-address oracle | Removed by retained oracle, 16 total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | implicit im2col | 12 | 0.38219 | 8.7% | 52.7% | 18.4% |
| 4 | Winograd | 12 | 0.14644 | 8.0% | 63.9% | 25.6% |
| 4 | joint codes | 12 | 0.10718 | 8.0% | 71.2% | 27.1% |
| 6 | implicit im2col | 12 | 0.06337 | 8.4% | 81.4% | 31.0% |
| 6 | Winograd | 12 | 0.01017 | 2.1% | 100.0% | 55.4% |
| 6 | joint codes | 12 | 0.00810 | 1.9% | 100.0% | 54.3% |
| 8 | implicit im2col | 12 | 0.00275 | 3.7% | 100.0% | 80.0% |
| 8 | Winograd | 10 | 0.00083 | 0.0% | 100.0% | 92.8% |
| 8 | joint codes | 10 | 0.00068 | 0.0% | 100.0% | 95.2% |

The 4-bit Winograd oracle removes 54.7% of the width at the same
16 reads per phase using transformed-plane addresses. Using the
ideal retained store with only four reads still leaves 89.9% of
the 4-bit Winograd witness width. These are medians, with no
universality claim about particular channels.

On these traces most switch weight already has a raw address
available by frame 2, and the median weight for which the first
read is later is zero for 4-bit Winograd and less than 1% at
6 and 8 bits. Address data coming early does not provide the
identity or weight of a later same-code collision. The oracle
uses those facts retrospectively. The capture therefore separates
early sampling opportunity from early knowledge of where to
sample, without measuring actual memory ports, issue deadlines,
energy or neural task quality.

## Evidence

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50270894688)
checks 5,000 small matching instances against exhaustive
enumeration, 12 captured regions and 108 width and family
combinations. The [manifest](index.json) binds 40 source and
input objects, the result capsule and the hosted log.
