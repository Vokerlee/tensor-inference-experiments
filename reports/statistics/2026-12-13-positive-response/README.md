# Positive response bases: native arithmetic and certificate evidence

Frozen source `942d0010d2b54dbe0f5bb41f4ad3b68b220b0982`, tag
`research/positive-response-basis-source-20261213-v3`;
[successful run 49140907391](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49140907391),
job 151165354387. The numerical compiler, scalar arithmetic, control circuits
and independent word verifier are unchanged from the first source freeze.
Only lossless evidence encoding and failed-output preservation changed after
the two storage failures recorded in the sibling failure directories.

The experiment checks late dyadic scaling before a finite, saturating scaled
E4M3 quantizer. It uses both the cap-at-one book and the finite E4M3FN book up
to 7/4. It does not claim complete E4M3FN hardware conformance. The candidate
retains 35 positive value sums for 18 requests on source scalars in [0,1]. It
uses at most nine positive copy contributions per source. For [0,2], it also
retains the original weighted product, giving 36 features and 19 requests.
These retained-state features are not native FP8 multiplier operands.

Eight unit contracts passed. The independent auditor checked nonnegative
factorization, 343,040 archived source queries **per book**, all products and
addition-tree levels in eight fixed native cases, outward FP32 bound graphs,
integer denominators, BF16 admission cells and six corruption categories.
The old source-product arrays were reused, not recomputed. The new native
cases consist of four fixed geometries evaluated with both books; they are
synthetic arithmetic cases rather than trained-model accuracy measurements.

The table counts admitted scalar queries over eight distinct value types.
They are repeated through 128 columns by an explicit alias map; these are not
128 independent value functions. Refusal means that the sufficient interval
crosses a BF16 rounding cell or the mass is zero; it is not proof of error.

| Source ceiling and case | Book | Positive | Occupied-class dictionary | Fresh FP32 | Signed repair | Proportional, no repair | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| 1, counter | Both, separately checked | 109 | 109 | 104 | 102 | 102 | 144 |
| 1, all classes | Both, separately checked | 143 | 143 | 143 | 143 | 31 | 144 |
| 2, counter | Cap at one | 148 | 148 | 138 | 108 | 102 | 152 |
| 2, counter | Finite saturation | 150 | 150 | 140 | 110 | 104 | 152 |
| 2, all classes | Both, separately checked | 150 | 150 | 150 | 150 | 8 | 152 |

The ceiling-one counter independently confirms a numerical limitation of the
declared signed circuit: its repaired numerator becomes zero after the large
contributions disappear, although the exact final mean is +2^-13 or -2^-13.
The positive circuit retains these small contributions and certifies their
correct BF16 rounding. The occupied-class dictionary certifies the same
queries, including the counter. There is no demonstrated admission advantage
over that strong control. A larger admission count than the fresh control
reflects different sufficient error bounds; it does not establish that fresh
FP32 computation is inaccurate on every refused query.

Each case retains a service ledger: source classification, range/count
acquisition, copy contributions, padded additions, decoder reads, metadata
preparation, query bound operations and required fallbacks. Counts expand to
128 physical columns despite verification aliases. They are not chip cycles
or energy. The 2 MiB input store is shared by both arguments; the result store
is a separate 2 MiB allocation. Bare feature/count payloads exclude query
certificate fields, shared tables, ranges and version bindings. No complete
resident implementation, target latency, energy saving or model benefit has
been established. Native integer support, free gathers/scatters and spare RHS
ports are not assumed. Correctly rounded REAL means and fresh FP32 product
trees are distinct reference contracts.

`manifest.json` binds 19 executed source/helper/premise files, the complete
hosted log and every archive member. The lossless 14-member archive is
1,746,798 bytes, with 7,730,534 raw member bytes, below the unchanged 8 MiB
limit. Its SHA256 is
`c1efb8717e6005113a44fee0d57881c4147233392b02dee89104dbb80f3c8d79`.
Typed arrays, ordered run lengths, shared record schemas and scalar instruction
aliases recover all original words, bindings, refused queries and trees.
`scripts/response_capsule_io.py` reads these JSON members; the audit file itself
is ordinary JSON. The first two oversized payloads were not exported and are
unavailable; their complete failure logs are retained without numerical claims.

The workflow uses standard Ubuntu 24.04, Python 3.12.16 and no additional
packages, models, cache or artifacts. Tests/producer/auditor used
2.00/21.04/24.07 CPU user seconds and 22,116/188,392/138,920 KiB maximum RSS,
within the frozen limits. These are verification resources only. In an
isolated environment, check out the tag, run the eight-contract suite, then
the producer and independent auditor using the pinned workflow commands.
There was no local numerical execution.
