# A directed native enclosure can rejoin data after two unequal-input stages

A fixed seven-stage programme lets reference and candidate simulation consume
**different decoded tensors**, then certifies their identical final encoded
output using only candidate inputs and paid weight summaries. A symmetric
radius from the same summaries fails that final data certificate. The active
analysis also retains uncertainty about past mode costs after the data rejoins.
This is a numerical construction using established interval/roundoff methods,
not a demonstrated simulator speedup, neural prevalence or novelty result.

[Complete evidence and reproduction](statistics/2026-12-13-relational-rejoin/README.md).
All four legitimate histories, 28 truth stages and seven active stages passed
independent integer replay, with every one of the 3,584 truth output words
checked. All 25 hosted controls passed. No models or weights were downloaded.

## Why the exact-data assumption had to be relaxed

The earlier [shadow-state experiment](2026-12-13-shadow-controller-stream.md)
maintains equal encoded data at each boundary. Its source-only allowance
therefore compares two native graphs on the SAME input. After an uncertified
mode changes the actual encoded tensor, reusing that equality would force a
reference input into the cheap trajectory and miss transported error.

The new active path keeps a box for the unknown reference input around the
available candidate input. It runs before any diagnostic reference trajectory
and makes zero reference calls. Every diagnostic history separately consumes
its own preceding decoded output. A control disables the reference function
and confirms that the complete active analysis finishes before that failure.

Both arithmetic graphs use M=1, K=128, N=128 BF16 operands and unfused FP32 RNE.
H has ordered partial additions; C has four interleaved chains with ordered
merges. Bias addition is explicitly rounded. Gradual underflow is included;
FTZ, fusion and arbitrary custom-device arithmetic are outside the contract.
Modes choose proposed output INT4/INT8 storage after BF16 conversion. They do
not change BF16 MAC arithmetic or the array's fixed output interface.

## A source-only native enclosure, including its admission conditions

Each fixed weight version prepares three vectors: maximum positive weight,
maximum negative magnitude and maximum absolute weight per input coordinate
across the output panel. A bias maximum is also stored. Given a candidate
row and a reference input box, positive weighted sums bound downward/upward
input transport, absolute candidate magnitude and reference magnitude.
They require O(K) products per panel, not another receiving GEMM.

The native allowance separates transported input difference from the two
arithmetic errors. Path depths include product rounding and explicit bias;
underflow has an absolute product-error term. Its stored constant uses the
full FP32 minimum subnormal rather than a half-unit literal that rounds tozero.
Addition of FP32 operands under gradual underflow needs no extra absolute term.
All bound operations and sequential endpoint operations round outward.

Before either active kernel, conservative source-magnitude checks establish
that every admitted reference/candidate intermediate remains within 2^127.
The algorithm does not compute H to validate that premise. Rejection means
that this particular sufficient admission check failed. It does not imply
that the real operation actually overflows. Tests cover subnormal products
rejected by the earlier normal-product domain and rejection without H access.

These are classical numerical ideas. [Rump's underflow-aware analysis](https://doi.org/10.1007/s10543-011-0342-4)
and the existing [finite-execution deviation formulation](https://arxiv.org/html/2603.13334v7)
are supporting baselines. Directed input relations and relational transfers
are also established, including [ReluDiff](https://doi.org/10.1145/3377811.3380337).
No new norm, underflow model or abstract-interpretation theory is claimed.

## The complete distinguishing programme

The first four stages retain the earlier legitimate prefix: initial ordered
versus four-chain rounding gives distinct BF16 EMA states, followed by fixed
warm observations. Encoded data remains common, with possible reference
statistics 1.5 through 193/128 and modezero.

The probe now has two weight-column groups: first column 53/4096, other columns
3/256. Its first output is 159/64; others are 2.25. The reference chooses
INT4, the unrepaired candidate INT8. Their decoded vectors become
`[2.5, 2, ..., 2]` and `[2.5, 2.25, ..., 2.25]`. The active analysis admits
both possibilities from its controller interval; it does not read the true mode.

A dense averaging matrix, with weights 1/128, then receives those OWN unequal
vectors. H produces 2.00390625, C produces 2.251953125. Their converted maxima
are 2 and 2.25, and both updated modes are high. Their decoded rows are 2 and
2.25 respectively. Mode agreement alone therefore has not repaired the data.

The final matrix uses weight 1/4096 and bias 1.5. H produces 1.5625, C produces
1.5703125. The directed enclosure retains the known nonpositive input change.
After BF16 conversion, both endpoint values map to INT8 code100, header-6,
and reconstruction1.5625: the upper endpoint is an even-code tie.

The symmetric envelope also admits 1.578125, whose code is101. It fails the
complete data gate even when granted the directed analysis's current mode
information. This is a gate comparison with the same S/E and rounding
allowances, not a secretly weaker symmetric controller implementation.

| Stage | Active possible modes | Complete directed data join |
| --- | --- | --- |
| Initial, settle and two warm stages | {low} | yes |
| Probe | {low, high} | no |
| Averaging | {high} | no |
| Final shrink and bias | {high} | yes |

For mixed-sign weight panels, separately maximized positive/negative summaries
can make the directed bound looser than the symmetric one. No universal
dominance is claimed. The signed-weight control checks soundness, while this
frozen nonnegative witness demonstrates the particular directional benefit.
Literal column groups and repeated values also permit reference specialization;
the experiment is not a query lower bound or representative trained layer.

## Rejoining data does not erase the policy-comparison uncertainty

Policy A adapts output storage; B always uses INT8. Their modeled common work
is seven GEMM instructions each. The actual logical code payloads are:

| History | Low modes | Code payload bits |
| --- | ---: | ---: |
| A, reference H | 5 | 4,608 |
| A, candidate C | 4 | 5,120 |
| B, reference H | 0 | 7,168 |
| B, candidate C | 0 | 7,168 |

The active analysis permits four or five low modes. Let w=p8-p4>0 be a
DECLARED code-interface price gap, o>=0 an observer-update price and kappa>0
an adaptive setup price. Its reference A-minus-B score remains in
`[kappa+7*o-5*w, kappa+7*o-4*w]`. The final data join cannot replace that
interval with the candidate's score. A winner can be certified when the whole
interval has one sign; otherwise the method must abstain or acquire information.
No physical energy prices or selected favorable hardware ranking are supplied.

## Paid costs and the remaining scientific gap

Preparation reads 98,304 weight entries and stores 9,240 descriptor payload
bytes for six versions, before layout/service overhead. The seven active
stages use 5,376 summary products and seven candidate GEMMs, with no reference
GEMM. Endpoint arithmetic, control checks, all admitted-mode encodings,
metadata service, allocation and temporary memory are additional paid work.
The retained software ledger is partial, not complete scalar instructions,
physical transactions, target cycles or total simulator runtime.

The target still returns 128 FP32 values, or512bytes, per output vector and
has its existing256-byte LHS service. Logical packet counts do not remove
those transfers. Prior selective-reference and quantized-prefix timing
negatives remain valid; this small verification is not a performance benchmark.

The result extends the exact-data construction through a real divergence and
subsequent rejoin, under a complete declared native range contract. Generic
interval/relational apparatus can express it already. A broader scientific
contribution still needs a useful compositional acquisition/cost construction
and comparison against equally informed implementations. More scalar witnesses
or another network/threshold grid alone would not meet that obligation.
