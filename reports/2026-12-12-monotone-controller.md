# A finite controller can preserve a comparison without preserving its trace

This fixed synthetic check implements a restricted comparison certificate
for two causal threshold controllers. It confirms an analytically predicted
binary32 cut shift and rejects a real-arithmetic substitution that would
incorrectly promise zero score correction. The result is a reproducible
construction, not a neural optimization, hardware speedup or novelty proof.

## Reference and observation contract

Both candidates use one shared, unknown producer value `theta` with a
**valid supplied** binary32 interval. Obtaining that interval is paid and
is not implemented by this experiment. Each two-step controller computes

```
u0 = 1{theta >= 0}
x1 = RN32(theta + d0*u0)
u1 = 1{x1 >= h1}
score = base + u0 + u1
```

`RN32` is one binary32 nearest-even addition with gradual subnormals.
There is no extra multiply/add or fused rewrite. Numeric `>=` includes
negative zero on the nonnegative side. The score is a declared additive
action count; it is not measured execution time or physical energy.
The comparative gap is `D=scoreA-scoreB`; a positive gap prefers B.

The actual finite transitions are monotone in the initial scalar. Each
guard is therefore a terminal segment of the ordered source-word alphabet.
Binary search compiles its cut, and a sweep over all cuts gives attained
score extrema. This includes causal dependence of the second guard on
the first update. It does not reconstruct the expensive producer or require
another producer matrix multiplication. Preparing the controller map,
querying it and obtaining a sound producer enclosure remain separate costs.

## Frozen families and observed complete-interval result

Every case uses the complete ordered binary32 alphabet in `[-1/4,3/4]`,
including both zeros and subnormals, through binary search rather than
enumeration. Six fixed closed subintervals are retained per family.

| Family | A `(d0,h1,base)` | B `(d0,h1,base)` | Full gap range | Comparative gap may change under producer substitution? |
|---|---|---|---|---|
| Causal | `(1,1.5,3)` | `(2,1.5,1)` | `[1,2]` | Yes |
| Identical | `(1,1.5,3)` | `(1,1.5,3)` | `[0,0]` | No |
| Zero feedback | `(0,0.5,3)` | `(0,0.5,1)` | `[2,2]` | No |
| Causal cancellation | `(1,0,3)` | `(2,0,1)` | `[2,2]` | No |

The causal-cancellation case has different internal states and an unknown
trace over the full interval, but its comparative gap is constant. The
causal case has a known winner while the gap itself can vary. Correct
relational analysis can also establish such facts; the construction is
not presented as a new general alternative to that established apparatus.

## The finite cut matters

For A in the causal case, exact real algebra gives the second cut `theta=0.5`.
The actual binary32 source cut is **`0x3efffffe = 0.5-2^-24`**. Adding one
at this word yields a midpoint that nearest-even rounds to `1.5`.
At the preceding word `0x3efffffd`, the updated value remains below `1.5`.
Two binary32 source words below the real cut already activate the guard.
The zero-feedback control retains the cut at exactly `0.5`.

On the closed source interval `[0x3efffffd,0x3efffffe]`, the gap changes
from one to two. A real-cut compiler would incorrectly predict a constant
gap of one. With the lower endpoint as the cheap producer and the upper
endpoint as the reference, the score correction is one. The real-cut
zero-correction promise is therefore false for this declared native program.

## Score-correction support and winner preservation are separate

For interval extrema `[dmin,dmax]` and the gap `Dcheap` at its lower
endpoint, the exact correction enclosure is
`[dmin-Dcheap,dmax-Dcheap]`. The support flag is `dmin<dmax`; the magnitude
bound is the maximum absolute correction endpoint. A false flag certifies
zero correction here because both producer values lie in the same interval
and use the same controller reference.

The full causal interval has correction enclosure `[-1,0]`, a true support
flag and known winner B. The crossing interval has correction `[0,1]`,
also with known winner B. Winner certainty cannot be substituted for
zero correction when estimating a mean comparative score.

## Negative feedback and verification

The separate control uses `u=1{x>=0.5}`, followed by separately rounded
`xnext=RN32(RN32(2*x)-u)`. It reads source binary digits. All 278 midpoint
trajectories for lengths `1,2,4,8` are preserved and exactly replayed.
Their last-guard winner alternates across respectively `2,4,16,256`
ordered source points. A flat connected constant-label representation
needs that many cells on these grids. This is not a lower bound on all
algorithms: compact bit expressions and direct execution remain possible.

Hosted [run 48997297935](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48997297935)
at source `67dc275228dd8fee79aa95caa7d8196f85078557` passed eleven tests.
An independent standard-library dyadic oracle replays all 496 search
queries, 236 paired source probes, sixteen cuts, 24 interval records and
278 negative-feedback trajectories. It imports neither the producer nor
NumPy. Tests reject a real-cut replacement, a false zero-correction flag,
changed search/source/state/range/trajectory data and missing cases.
The [complete evidence](statistics/2026-12-12-monotone-controller/README.md)
retains both reports, full log, hashes and restoration information.

The compact range claim uses the mathematical monotonicity premise; these
probes do not exhaust all source words or prove a universal floating-point
program property. Independent per-step errors, different producer values
per policy, multidimensional uncertainty, contention and final network
quality are outside this test. The next question is whether a useful
restricted comparison interface survives those actual dependencies at an
acceptable total cost, rather than whether more copies of this example pass.
