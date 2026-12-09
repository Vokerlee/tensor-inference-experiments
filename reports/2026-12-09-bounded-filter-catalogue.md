# Bounded short-filter catalogue: extra admission with additional transforms

An exact search over a declared ternary five-product class produces 46
realizations, including the six earlier controls. On the existing frozen inputs,
the 40 additional entries save **0.206%** of N128-weighted products for the SANA
decoder and **0.548%** for Wan, beyond the preceding augmented menu. Every actual
improvement is six products to five. All 40 entries also require three source
additions per lane and seven output contributions, versus one/two and six for
the earlier six realizations. This is a small additional admission opportunity,
not an established energy gain or a claim of new filtering identities.

## Search and numerical contract

The operator is `y0=a*u+b*v+c*w`, `y1=b*u+c*v+d*w`. Each five-product
decomposition uses nonzero ternary source and weight forms with L1 norm at most
two, and nonzero ternary output pairs. Exact rational elimination checks 1,626
hyperplane-grouped combinations of 36 normalized product matrices; two matrices
lie in the Hankel subspace. This classification is restricted to that finite
alphabet and normalization, not arbitrary bilinear algorithms.

Admission requires active source POT exponent spread at most one, each formed
source code within ±127, and an absolute prefix bound below `2^24`. W7 codes
share one POT scale across kernel taps for each output channel; exponents stay
in [-50,50]. Zero-source scale metadata is ignored. Every product and output
reconstruction prefix is bounded on the common fine grid. The guarantee concerns
the specified binary32 reference and unchanged cross-K retirement order, not
arbitrary MMA, integer hardware or photonic arithmetic.

Independent tests reconstruct all coefficient tensors and compare admitted
executions with integer/direct references at K128/256. Historical finite tests
include 625 scalar and 390,625 two-lane Q2 cases, 18,032 exact FP32 output words
and constructed native-width admission witnesses. These support the stated
checks; finite enumeration does not establish unrestricted completeness or
network-quality guarantees.

## Unchanged populations and complete replay

The [previous study](2026-12-09-single-mix-filters.md) defines the same frozen
sources and prior controls. SANA uses 48 DC-AE operators from 24 decoder layers,
two input sets and 16 fixed 6×6 regions per operator. Wan uses 126 already saved
native calls from 18 available layers over three clips, including short/long
views of the same video. All pairs remain inside a call. Current A8/POT/G256
encoding is separate from the earlier P6/G128 persistent-cache experiment.

| N128-weighted products | SANA DC-AE | Wan decoder |
|---|---:|---:|
| Previous augmented menu, including optimistic four-product path | 437,404 | 463,868 |
| Above menu plus complete bounded catalogue | 436,505 | 461,324 |
| Previous five-only augmented menu | 438,481 | 464,762 |
| Five-only menu plus catalogue | 437,582 | 462,218 |
| Additional products saved under either control | 899 | 2,544 |
| Improved row/K groups | 273 | 590 |

Clean public source `d1681113cdd024b88e657f8336492662822bc4f2` reproduces every
prototype per-row cost, admission statistic, chosen index, maximum and anchor.
The public field `catalogue_argmin` replaces the ambiguous prototype name
`selected_algorithm`: an argmin is actually used beyond the preceding menu only
where `improved_over_previous` is true. Invalid costs are encoded as 100.

[Complete statistics](statistics/2026-12-09-bounded-filter-catalogue/README.md)
retain both execution receipts, all 174 pairs of row plans, source manifests,
runtime hashes, developmental sources and failures. No model or weight tensor
is duplicated. The portable independent audit requires no model/input loading.

## Why fewer products do not yet imply a useful implementation

| Weight banks / source additions per lane / output contributions | Schemes |
|---|---:|
| 4 / 2 / 6 | 4 |
| 5 / 1 / 6 | 2 |
| 4 / 3 / 7 | 24 |
| 5 / 3 / 7 | 16 |

Every improved measured row uses an additional entry with five nonzero products
and seven nonzero output contributions. The previous menu costs six, so its
direct path has no zero/equal/opposite reuse. Thus this increment saves one
product but adds three source additions per lane and one output contribution
relative to direct execution. Source additions may be shared across N panels;
output work repeats for each panel. Shifts, guards and setup remain additional.

The complete menu expands the source-form union from 10 to 14 and weight-bank
union from seven to nine. New forms are `a±c` and `b±d`; new banks are `u±w`.
For the explicit hypothetical reservation M512/K256/N128, storing every narrow
source form and all byte weight banks requires 2,129,920 bytes, already above a
2 MiB shared argument budget before scratch/metadata. The previous six-mode
union requires 1,540,096 bytes. This rejects that particular all-resident layout,
not every streaming or smaller-cohort implementation. Rejected forms are not
assumed to contain valid byte data; the calculation reserves slots only.

At a 256-byte issue and N128 FP32 return, one avoided product removes one issue
and one 512-byte return in that execution model. An extra output contribution
can introduce another read/update/write if materialized separately; fused
reconstruction can behave differently. Counts do not specify ports, memory
transactions, cycles or energy. A useful design must pay source formation,
observation, weight preparation/residency and output reconstruction together.
This small component does not justify another full-model capture or threshold
sweep on its own.
