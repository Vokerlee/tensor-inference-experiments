# Intrinsic rounding information helps, but exact metadata is not a cheap monitor

On the retained product traces, ordinary guard/round/sticky information gives
tighter local error decisions than an exactness-aware half-ulp sum. At eleven
significant bits and a 2% relative budget, it certifies 79 traces versus 33.
However, uniform eleven-bit accumulation already meets that budget on every
nonzero-reference trace in this inspected corpus. Better certificates alone
therefore do not establish an adaptive-computation or energy benefit.

This is an information-feasibility screen. Error-interval endpoints are summed
exactly; that is an optimistic model of metadata processing, not a low-cost
hardware implementation. A naive pair of floating endpoint records can itself
erase accumulator-storage savings.

## Arithmetic, observations and reference

Reuse only the 144 frozen trajectories of 256 already formed binary32 product
words retained in the [earlier primitive experiment](2026-12-09-prefix-tie-mask.md).
The model adds those supplied terms in order using binary nearest-even rounding
with `p = 8, 11, 16` significant bits, including the hidden bit. It keeps a
binary32 exponent domain and rejects unsupported intermediate ranges. Signed
zero and IEEE exception flags are outside the value contract.

The reference is the ordered `p = 24` sum of the **same supplied products**.
This is not a new GEMM, original-operand quantization analysis, a complete FMA
model, a once-rounded exact-real dot product or native FP8 accumulation.
With an eight-bit exponent, the respective logical scalar formats have 16,
19 and 24 storage bits; they are not eight-, eleven- and sixteen-bit formats.

For each exact pre-rounding sum, the model exposes its sign, rounding-unit
exponent, rounding direction and discarded fraction prefix/sticky information.
Two explicit fraction bits plus sticky give ordinary GRS. Four or eight
fraction bits require **additional proposed observations**. The error enclosure
uses only those fields, not the full discarded fraction or the reference value.

The sum of local defects equals the difference from the exact sum of supplied
terms. To compare with the finite reference, add a classical allowance
`B = gamma_256 * 256 * max(abs(term))`, with
`gamma_256 = 256 * 2^-24 / (1 - 256 * 2^-24)`. Current maximum tracking is paid
metadata work; no second product is assumed. The reference's true exact error
is retained as an **offline oracle control**, not available to the policy.

Given candidate value `q` and a valid reference-discrepancy radius `R`, the
relative gate requires `abs(q) > R` and `R <= epsilon * (abs(q)-R)`.
No denominator epsilon is inserted. Twenty-four trajectories have zero
reference and zero candidate in all three modes; their relative error is
undefined, and every relative gate fails closed. Tables retain these cases
in the 144-row denominator and report safe counts only for the 120 nonzero
references. Forty-eight traces have no low-mode rounding at all, including
those 24 zero cases; they must not be presented as a new monitoring benefit.

## Complete local admission counts

Each row gives certified counts at relative budgets **0.5%, 1%, 2%, 5%**.
The half-ulp control already skips exact updates. All methods use the same
finite-reference allowance and fail closed at zero reference.

| Significant bits | Observation | 0.5% | 1% | 2% | 5% |
|---:|---|---:|---:|---:|---:|
| 8 | Half-ulp control | 24 | 24 | 24 | 24 |
| 8 | Direction/exactness | 24 | 24 | 24 | 26 |
| 8 | GRS | 24 | 24 | 24 | 33 |
| 8 | Four fraction bits | 24 | 27 | 37 | 68 |
| 8 | Eight fraction bits | 34 | 50 | 74 | 105 |
| 8 | Actually within budget | 51 | 63 | 82 | 108 |
| 11 | Half-ulp control | 24 | 25 | 33 | 61 |
| 11 | Direction/exactness | 24 | 30 | 48 | 93 |
| 11 | GRS | 29 | 43 | 79 | 112 |
| 11 | Four fraction bits | 52 | 91 | 108 | 120 |
| 11 | Eight fraction bits | 86 | 107 | 116 | 120 |
| 11 | Actually within budget | 113 | 119 | 120 | 120 |
| 16 | Half-ulp control | 90 | 107 | 116 | 120 |
| 16 | Direction/exactness | 97 | 110 | 118 | 120 |
| 16 | GRS | 102 | 110 | 118 | 120 |
| 16 | Four fraction bits | 104 | 111 | 118 | 120 |
| 16 | Eight fraction bits | 104 | 111 | 118 | 120 |
| 16 | Actually within budget | 120 | 120 | 120 | 120 |

The full capsule also preserves every oracle-reference comparison. For example,
at eleven significant bits, eight observed fraction bits and 0.5%, replacing
the conservative reference allowance by its true offline error increases
admissions from 86 to 111. This diagnoses reference-bound slack; it is not a
deployable way to obtain those extra admissions.

The largest GRS-versus-half-ulp improvement here is an information result.
At two-percent accuracy, static eleven-bit accumulation is already a strong
observed control. At eight significant bits and 5%, GRS adds only nine
nontrivial admissions over the 24 exact nonzero traces. These selected scalar
trajectories are not complete physical N128 cohorts or independent neural
examples, and no whole-array admission rate follows.

## An observation-limit witness

The tests also construct two BF16 source vectors with the same multiset, fixed
alternating weights and the same low-precision accumulator values, GRS flags,
rounding directions and unit exponents at every step. Their exact ordered
binary32 results differ. Consequently, those flags plus permutation-invariant
source statistics do not identify the reference error exactly.

This is a restricted observation-fibre example, not a lower bound for every
hardware observer: position-sensitive weighted statistics can distinguish
the sources, and the witness's weights have simple structure. It does not
invalidate other disclosures' richer numerical metadata or claimed domains.

## Verification, evidence and prior comparison

[Run 48936562777](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48936562777),
job 150511188735, succeeded on its first attempt at source
`4142ba3e5d0a6edd69b63481bdcc5633faaebbac`.
Four tests and an independent auditor checked **432 trajectories, 110,592
updates, 2160 method records and 17,280 budget decisions**. The auditor decodes
the original binary32 words into one exact integer lattice, rounds by integer
bit length and checks every candidate prefix and every GRS/tail/sticky/exponent
observation. It imports neither the producer nor its Fraction rounder.

All trace words, observations, interval summaries, decisions, controls, audit
and exact reconstructible log are [retained](statistics/2026-12-12-intrinsic-roundoff/README.md).
Producer time was 6.45 seconds / 49,068 KiB maximum RSS; auditor time was
3.11 seconds / 46,696 KiB on the hosted CPU. These do not measure a chip.
No local numerical work, models, weights, captures or receiving products were added.

Arithmetic-generated quality information already has substantial precedent,
including [validated sticky accumulation](https://doi.org/10.1109/12.589241)
and [retained error fields](https://patents.google.com/patent/US20180067722A1/en).
This probe neither invents that principle nor reproduces those implementations.
Patent comparisons here concern technical descriptions, with no legal conclusion.

## Practical decision

Proceed only if a **different finite metadata representation** can retain useful
decisions at a justified total cost. For instance, keeping two endpoint floats
with the same eight-bit exponent domain costs
`(p_data+8) + 2*(p_monitor+8)` bits per active accumulator. With `p_data=8`
and even `p_monitor=2`, that is 36 bits before control, exceeding a single
32-bit reference accumulator. This excludes a storage-saving claim for that
specific naive design, not every shared-exponent or integer monitor.

Any alternative must compare direct accurate integer/block-floating
accumulation, strong fixed modes and existing compensated designs. It must pay
observation extraction, reductions, counters, exponent handling, state routing,
all active accumulators and complete low-pass/replay cost. An FP32 output
interface remains 128 scalars; narrower internal precision does not alter it.
No efficient monitor, final-network accuracy, target energy benefit or novel
main research algorithm is established by these admission counts.
