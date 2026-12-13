# Adaptive quantizer error envelopes and their source-model limits

Compact retained error responses matched the independently computed best and
worst encoding errors in the prescribed continuous-source cases. The controls
also showed where exactness ends: changing codebook parity, restricting the
source to BF16, assigning different coordinate radii, or correlating possible
sources changes what can be inferred from the same observation.

Canonical source: `c7137ec53474f8a9f6fcc505218cce44154c07a1`.
[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49075556384).
[Complete tables, witnesses, oracle branches, logs and hashes](statistics/2026-12-13-quantizer-error-envelope/README.md).
This extends the [base profile experiment](2026-12-13-dyadic-error-profile.md);
the base helper and its earlier evidence are unchanged.

## Numerical question

The reference activation block X contains normal BF16 values or zeros. Every
alternative real coordinate may vary independently within the same absolute
radius delta of its reference. The radius is an input contract; this experiment
does not infer a justified radius from empirical network errors.

The tested ideal quantizer uses symmetric integer codes from -q through q,
chooses the smallest range-covering power-of-two step, and rounds to nearest,
with even ties. The all-zero source reconstructs to zero. Error means the maximum
absolute coordinate reconstruction error, rather than receiving-matrix error or
final model quality. Scale arithmetic is exact and clipping is excluded.

The question is whether retained source information can determine the smallest
and largest errors among all alternatives, despite each alternative choosing
its own scale. This is stronger than asking whether a fixed scale is safe.

## Candidate identities and retained information

Let M be the maximum source magnitude. For exponent a, the profile response is
the maximum reference distance to the binary lattice of step2^a. For M>delta,
the candidate minimum error is the positive part of the response at exponent
ceil(log2((M-delta)/q)) minus delta. If M<=delta, the minimum is zero. The producer
constructs an actual source witness; the auditor recomputes its chosen scale and
error directly. The witness is diagnostic source reconstruction, not work done
by a metadata-only observer.

For odd q, the candidate supremum is the smaller of half the largest possible
step and the reference response at that step plus delta. The largest exponent
is ceil(log2((M+delta)/q)). A supremum can be approached without being attained:
the q1 singleton control retains this distinction at a strict scale threshold.

An ordinary profile retains responses from its first covering exponent L through
its saturation horizon. At most one extra response at L-1 is needed for the
minimum query over arbitrary radii. When M>2delta the requested exponent cannot
fall below L-1; when M<=2delta the minimum is already zero. No premise relating
delta to a later admissible error tolerance is needed for this query rule.

The BF16/qmax127 control needs no extra error field for the minimum query:
source spacing forces a zero minimum when its needed response would lie below L.
This source-format-specific control is stronger than claiming every precision
requires a guard. At qmax7, the same ordinary profile can conceal different
needed fine-grid responses. The maximum q7 profile with its extra response still
uses fewer total error fields than the maximum ordinary q127 profile.

These are mathematical identities under review, with the finite verification
below. Generic mergeable summaries, complete abstractions and robust-control
quantifier distinctions already have established literature, including
[Agarwal et al.](https://doi.org/10.1145/2500128) and
[Teuber et al.](https://doi.org/10.34727/2025/isbn.978-3-85448-084-6_12).
This experiment does not establish a new general apparatus or novelty priority.

## Independent verification

| Scope | Complete prescribed coverage |
|---|---:|
| Reference profiles | 26 |
| Main continuous cases | 144 |
| Additional even-q / open-supremum cases | 2 |
| Resource examples / local packet cases | 8 / 136 |
| Independent oracle records / scale rectangles | 282 / 817 |
| Strict-anchor branches, including empty branches | 3,334 |
| Nonuniform-radius finite alternatives | 66 |
| Correlated source states | 2 |
| Corruptions rejected | 4 |

The eight semantic tests and independent exact-rational audit passed on the first
frozen run. The independent oracle intersects each source box with the range of
each possible actual covering scale. A coordinate and sign must witness a
strictly exceeded lower scale threshold. In every nonempty rectangle it enumerates
finite code centers, midpoints and endpoints to obtain coordinate extrema, then
combines them. It does not use the proposed identities as expected answers.

For boxes containing zero, the oracle explicitly checks the zero minimum and
certifies that all omitted finer scales have half-step error below an already
obtained supremum. The complete branch evidence is factorized, not reduced to
only successful summaries. General results for arbitrary block sizes and source
parameters remain mathematical arguments; this finite audit does not prove them.

## Controls that prevent broader conclusions

**Missing query information.** At q7, sources(7.03125,7,6,4,0) and the same vector
with last coordinate6.5 have identical ordinary profiles. At delta1/16 their
minimum errors are0 and7/16. Their extra fine responses differ. Treating an
unsupported ordinary response as zero would erase a real distinction.

**Even code bound.** For q2, X=(1.875) and delta5/8, the proposed upper expression
is3/4 while the independent true supremum is1/2. The expression remains a bound;
its equality statement needs the odd-q condition. The scale-change threshold is
a lattice midpoint for odd q and a lattice point for even q.

**Finite source format.** For X=(127.5), q127 and delta1/4, the continuous minimum
and supremum are1/4 and3/4. The only admissible BF16 source is127.5, whose error
is1/2. Continuous exactness cannot be reported as exact finite-format extrema.
A separate paid statistic, the minimum distance to a distinct admitted BF16
number, identifies the unchanged source when delta is strictly smaller than that
gap. Signed zeros are identified numerically; subnormal source values are excluded.

**Nonuniform uncertainty.** With coordinate radii(0,1/2), q7 and references
(7,6.5) and(6.5,7), the whole guarded profiles are identical but minimum errors
are0 and1/2. Each case retains all33 admitted finite second-coordinate values.
Replacing the radius vector by its maximum is a relaxation that loses the
coordinate binding; the uniform formula is not exact for this different set.

**Correlated sources and plan quantifiers.** For sources(64,64,64,1/2) and
(64,1/2,64,64), q127 packets of capacity2, exact monomer fallback and tolerance1/4,
every adjacent pair is possible but none is universally safe. All tilings give
the possible optimum2, actual optimum3 for either source, and universally safe
plan optimum4. Thus local possibilities cannot always be glued into one source,
and observing the source before planning differs from using one universally
safe plan. This control is outside the independent-box subclass; it does not
disprove a tighter result restricted to that subclass.

## Conditional resource composition

The eight resource cases use independent continuous boxes, q127/capacity2 and
q7/capacity4 options, exact one-unit fallback and arbitrary internal underfill.
Each packet has the same declared256B LHS-only price. Both q modes are proposed
integer interfaces; these dimensions are not an assertion about native FP8.

A local interval is possible if its minimum error is at most tolerance1/4,
and guaranteed if its supremum is at most that tolerance. All legal plans are
retained. In every tested box, minimum witnesses for the disjoint packets in
a possible-optimal plan can be glued into a source whose directly checked actual
optimum realizes the possible lower bound. The guaranteed-plan count bounds the
actual optimum above. Tightness of the pessimistic bound within this subclass
is not established here.

This is a relaxed numerical count model: real witnesses and exact fallback need
not have physical BF16 encodings. It does not measure total transfers or energy.
RHS and result traffic, observer work, source acquisition, packing, ports and
scale storage remain charged separately. Variable prices, alignment, history
and a nonoptimal execution policy require different resource contracts.

## Practical interpretation

The retained profile answers numerical questions; it cannot emit the quantized
operand without reading source values. Its extra guard and source-gap field
cost observation and storage. The evidence records response requests and field
counts, rather than converting logical operations into hardware cycles.

A fused direct quantize/error check remains a strong baseline for one known
query. The candidate use is repeated decisions with later budgets or changed
source contracts. Demonstrating that reuse amortizes observation cost, and
obtaining a sufficiently useful upstream uncertainty bound, are still necessary.
No full GEMM, network-quality campaign, target-energy model or claimed device
speedup is part of this verification.
