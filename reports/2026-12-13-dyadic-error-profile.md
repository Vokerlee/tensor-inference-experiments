# Late-tolerance error queries with bounded dyadic profiles

A bounded profile preserved the prescribed maximum-error queries through changing
source maxima and whole-block merges. Eight tests and an independent exact-rational
audit passed on the first frozen hosted run. The same evidence verifies two
information-loss controls: a fixed-tolerance summary cannot answer every later
tolerance, and a complete block profile cannot answer arbitrary positional queries.
This establishes the finite construction checks below, not a practical energy gain.

Canonical source: `d9ff83797cfc21d23aa9452b00bbfd4c32afa783`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49070761875).
[Complete tables, traces, logs and hashes](statistics/2026-12-13-dyadic-error-profile/README.md).

## Query and representation contract

Inputs are normal BF16 words or signed zeros. Integer codes have magnitude bound
q<=qmax, where qmax is declared before summarization and tested at7 and127.
Reconstruction rounds to the nearest binary grid with an explicit range-covering
condition; clipping is excluded. The query asks for the maximum absolute source
reconstruction error, with the tolerance chosen later. It does not bound receiving
matrix errors or final neural-network quality.

The profile keeps the source maximum M and errors for grid exponents from
L=ceil(log2(M/qmax)) through U-1, with U=ceil(log2(2M)). A covering query for a
later union has exponent at least each child's L. At exponents U and higher,
all source values round to zero, so the response is M. A zero block is an identity.
The two tested code bounds require at most four and eight explicit error words.

For a whole-block union, responses combine by maximum. Newly needed coarse
responses are obtained from the stored saturation value. The implementation uses
this operation for streaming updates, including before the final maximum is known,
and for left, right and balanced merge orders. It retains all intermediate states.

This is an instance of existing [mergeable-summary theory](https://doi.org/10.1145/2500128).
Generic merging, range statistics and runtime precision selection are prior art.
Neither the general apparatus nor this numerical specialization is asserted novel
by a successful finite audit.

## Complete prescribed verification

| Scope | Checked coverage |
|---|---:|
| Normal BF16 words, both signs, plus signed zeros | 65,026 |
| Singleton profiles at qmax7 and127 | 130,052 |
| Sign-paired retained rows | 65,026 |
| Retained active error fields | 381,508 |
| Source-bank merge cases | 36 |
| Streaming intermediate updates | 500 |
| Source masks / later anchor queries | 128 / 896 |
| Expected corruptions rejected | 4 |

Both signs were evaluated. Their equal profiles share one stored row with explicit
source-word bindings, so the complete archive avoids duplication without dropping
checks. The independent auditor imports no producer, core helper or earlier
rational oracle. It decodes BF16 words as exact rational values, derives scale
bounds independently and compares neighboring grid points directly.

The full scalar domain covers subnormal ERROR metadata even though subnormal
sources are excluded. Metadata are integer bit words and cannot be flushed to zero.
At the largest binade an error may remain BF16-representable even when a rounded
reconstruction exceeds BF16. A valid profile response does not admit a consumer
whose scale or reconstructed operand is outside its declared format range.

General proofs for arbitrary block lengths and query families remain mathematical
arguments; finite source enumeration and36 merge fixtures do not execute them.
No exceptional values, clipping, nonbinary scales or stochastic-rounding contract
are silently added to this nearest-grid experiment.

## What the controls distinguish

At tolerance1/4, sources(7,1/8) and(7,3/16) have the same maximum and coarsest
safe exponent. At covering q7 scale1, a later tolerance1/8 accepts only the first.
The full profile preserves the two different errors. Thus selecting the tolerance
before capture and allowing it to be chosen later require different information.

The sources(7,9/8) and(9/8,7) have identical complete profiles. Their first-coordinate
queries, each with its own covering q7 scale and tolerance1/16, differ. Whole-block
union support cannot be promoted to arbitrary subvector or convolution-gather
support. Finer atoms, boundary source data or paid reconstruction are alternatives.

The128-mask family keeps an anchor64 and seven optional powers of two. A later
anchor127*2^k selects scale2^k in the SAME q127 format. Each of seven late tolerances
recovers one source bit through its pass/fail answer. All128 answer vectors were
distinct in the retained finite evidence. This is a declared distinguishability
family, not a tight general metadata-space bound.

For(7,9/8), scale1 and tolerance1/4, direct reconstruction admits the candidate.
A zero-error-only control and the blanket half-step bound refuse it. These weak
controls do not replace the stronger direct quantize/error comparator.

## Acquisition and cost limits

Using16-bit error words and a16-bit maximum, the maximum profile record is10B at
qmax7 and18B atqmax127, or12/20B in a proposed four-byte-aligned layout. For one
128-coordinate block, the raw BF16 input is256B. These layouts exclude record
identity/version and optional headers; they do not establish physical transactions,
ports, area, cycles or energy. A profile still needs observation work and storage.

Each streaming update records logical residual evaluations, response requests,
comparisons, fields written and an upper bound on exponent-window evaluations.
These are construction-operation counts, not hardware timing. The actual quantizer
still reads source values to emit operands; the profile cannot reconstruct them.

A strong practical baseline fuses direct quantize/error checking with operand
emission. For one known tolerance or one consumer, that path may avoid an extra
source pass and be cheaper than preparing several profile entries. A fixed-tolerance
safe-exponent summary is also smaller. A profile is a candidate for repeated late
queries or alternative groupings; amortization and a useful downstream error
contract remain to be demonstrated. Reduced metadata size alone is insufficient.

A one-unit-per-cycle observer cannot feed a four-unit-per-cycle proposed integer
mode without parallelism, buffering or reuse. Current BF16/FP8 interface dimensions
do not establish an implemented integer mode or observer throughput. This campaign
uses no device timing, CUDA benchmark, pretrained model or additional full GEMM.
