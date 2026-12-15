# Complete forward receivers: partial Gram contrast discrimination

The partial-row observer produces valid decoded-real contrast intervals on
the frozen cases, but a small descriptor does not automatically provide a
useful decision or a cheaper implementation. At eight selected coefficients
per row, none of the 24 records improves the strongest simple upper bound.
At 128 coefficients, 20 records have a nonempty interval of nonnegative error
allowances where the refined certificate admits and the simple controls do not.
This is a property of the saved budget frontiers, not a population admission rate.

The [first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49524337997)
passed all 24 cases, 240 level records and five corruption controls. Exact
dyadic/rational evaluation is a reference model; deployed finite observer
arithmetic, network accuracy and device energy were not evaluated.

## Data and comparison

The existing ConvNeXtV2-tiny capture supplies complete reconstructed fixed-weight
matrices for `stages.0.blocks.{0,1,2}.mlp.fc2`, each N=96 and K=384. Each has
four saved pre-fc2 GRN output rows from input index zero. These are twelve
spatial cases from one image on a frozen modified trajectory, not twelve
independent images or newly executed coarse network trajectories. The receiver
is the retained reconstructed INT8 weight bank, not the original checkpoint.
No checkpoint, model or dataset was downloaded.

All K384 coordinates and all N96 outputs participate, including cross-panel
terms. No independent-error assumption is made for K128/K256 partials. The
physical device's N128 return and K128/K256 issue formats remain separate
mapping obligations.

Each source is encoded with current K256 fine INT8 scales. The fine quotient
rounds to binary32 before integer nearest-even rounding. Coarse 4/6-bit shift
queries and reconstructed words are explicit local encoders. They do not imply
native INT4/INT6 execution support. All stored coefficient and radius conversions
are checked against independently decoded binary32 values.

For residuals `a=qf-x`, `c=qc-x`, the contrast is
`D = ||Vc||² - ||Va||² = (c-a)ᵀ G (c+a)`, with `G=VᵀV`.
Selected coefficients define `B`; prepared radii bound every row of `G-B`,
including rounding of retained coefficients. The active evaluator accesses
only source state and that descriptor. Direct receiving labels are computed
after every active record is fixed. The independent auditor imports neither
the candidate evaluator nor its producer and reconstructs receiving outputs
directly. A full-column-rank premise is unnecessary.

Controls include the row-l1 norm bound, weighted quadratic majorant, zero-row
contrast bound, exact duplicate-pattern diagnostics, direct `Vu` plus sparse
`Vd`, and the ordinary two-residual evaluation. Grams and scalar metadata are
prepared from weights only. Their construction, versioning and storage remain
paid; rational active evaluation is optimistic relative to a finite observer.

## Work and traffic qualify the positive frontier

The changed-coordinate support is large: 344–365 of384 coordinates for the
4-bit queries and281–301 for the6-bit queries. Sparse code changes therefore
do not make these particular inputs cheap by themselves.

One concrete case, block0/row0/6bits, already has a nonempty new budget interval
at64coefficients per row. Its saved logical ledger is:

| Quantity | Fresh level64 | Literal cascade through64 |
|---|---:|---:|
| Selected coefficient products | 18,240 | 36,195 |
| Descriptor payload reads, bytes | 110,580 | 226,290 |
| Source-word gather bytes | 218,880 | 434,340 |
| Retained source words, bytes | 4,608 | 4,608 |

The matched direct `Vu`/sparse`Vd` control uses64,224products in that case.
The level64 descriptor occupies148,992logical bytes per layer, before alignment,
compared with147,456bytes for the decoded FP32 N96/K384 receiver. Matrix codes,
scales, caching and actual transactions require their own representation model.
Fewer selected products therefore do not establish lower traffic or energy.

For the same case at128coefficients, a fresh evaluation has36,480selected
products, but the literal cascade has72,675, exceeding the64,224direct products
before outer products, tails, encoding or setup. The current implementation
repeats prefix work: it does not pretend that the last level's cost is the
whole cascade cost. Incremental prefix reuse is a legitimate stronger control,
but it is not implemented or a novel contribution established by this run.

Exact source encoders, conversions, Gram preparation, descriptor rounding and
simple-control work have separate records. Sorting comparisons and exact
arithmetic internals are not a complete host/device cost model. Host resource
measurements, including the auditor's107,464KiB maximum RSS, concern the test
environment alone.

## Evidence and limits

The [complete evidence capsule](statistics/2026-12-15-partial-gram-forward-contrast/index.json)
binds the unmodified hosted log, exact report, prepared descriptor words,
radius words, source hashes and independent audit. Its eight-member ZIP is
2,769,877bytes; raw members total3,812,605bytes. Input archives are referenced
by hash rather than copied again. GitHub log chunking inserted a UTF-8 BOM;
transport normalization removed that marker and checked the original capsule
byte count and SHA256. No numerical rerun or acceptance change was needed.

Source revision: `766add73765e99cae4ca793e6e85bc19be60575d`.
The five rejected corruptions cover wrong source association, a deleted outcome,
an omitted radius, a missing unchanged-coordinate residual term and a changed
prepared coefficient. This validates the declared records, not arbitrary future
inputs, full-network quality, native accumulator conformance or novelty.

The useful outcome is a constrained positive client together with a cost
obstruction. Small coefficient prefixes did not help; some larger prefixes
improve the decision bound, while their memory and cumulative work are material.
A native implementation would additionally need outward evaluation and the
reference-arithmetic loss bridge. Neither an energy optimization nor a reason
for a larger model sweep has been established.

Reproduction uses the stdlib producer and separate auditor with the bound input
archives. The workflow pins Python3.12.16 on standard hosted CPU, without
numerical packages, caches, artifacts or GPU. Source and data hashes are in the
capsule index. Local replay was not performed.
