# Native observation: final cut size differs from acquisition state

The fixed native check passed eight tests and the prescribed factorized tables.
For the binary32/BF16 case with an early fixed terminal sign predicate, all 128
allowed initial fragments have different future-answer functions, while the
completed predicates have exactly 9 possibilities. Thus the finite example needs
at least 7 logical bits across the prefix cut, although a completed answer
function can be encoded in 4 bits. This is an access-contract result, not a
physical-memory or performance measurement.

Canonical source: `b9cc8ce1b883553c03a5f2a382af7434a3879b6f`, tag
`research/streaming-acquisition-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49055753327).
[Full tables, provenance and log](statistics/2026-12-13-streaming-acquisition/README.md).

## Numerical and access contract

Binary nearest-even accumulation has p significand bits. In unitsu, define
U=2^p, blocks A=(1,2,2,1,1,1) and B=(2,1,2,1,1,1), and incoming contexts
s_i=U-8i. A word z of n blocks gives the earlier verified ordered result
U+4c_i, where c_i=n-i+suffixones(z[i:]). Append -U and -(4r-2). The native
result becomes 4(c_i-r)+2; its sign predicate is c_i>=r with margin at least 2u.
Every prescribed cancellation pair is checked using the existing rational
native-rounding oracle, independently of the new cut decoders.

Preprocessing receives the product tape before the initial accumulator is
available. Forward acquisition has one pass and no later source access, external
log or uncharged scratch. Afterward ONE arbitrary allowed context is supplied.
The terminal predicate and constants in the early cases are known throughout.
This does not describe ordinary GEMM with an initially known accumulator.

## Complete early fixed-contract cases

For n=3m, r=4m, all first-m-block words a are allowed. The final 2m blocks have
v trailing ones, v=0..2m. Native prefix and future transition tables cover every
prefix, future and context. Each pair of initial fragments has an explicitly
retained common-future/common-context witness with different final signs.

| p | m | n | Distinct prefix functions | Final predicate functions | Logical prefix/final bits |
|---|---|---|---|---|---|
| 6 | 1 | 3 | 2 | 3 | 1 / 2 |
| 7 | 2 | 6 | 4 | 4 | 2 / 2 |
| 8 | 3 | 9 | 8 | 5 | 3 / 3 |
| 24 | 7 | 21 | 128 | 9 | 7 / 4 |

The counts are separate stages of the same access problem; they need not order
the same way in small instances. Across all four cases, the preserved tables
cover 142 initial fragments, 8,163 pair witnesses and 42,964 whole queries through
lossless factorization. There are 3,949 independently rounded cancellation pairs
across the early and late protocols. Same-histogram fragments can have different
predicates, providing the required source-order negative control.

For p24 take u=2^-23. The 126 initial terms plus the two fixed tail terms -2
and -110u fit K128. Every input term is exactly BF16. Results after cancellation
also remain exactly representable in BF16. Encoding the LARGE intermediate
accumulator as BF16 before cancellation changes some signs; that negative control
is retained. Merely observing a BF16 endpoint cannot replace the retained FP32
state. All-one receiving weights extend this to 128 equal columns; they do not
establish 128 independent hard columns or a current predicate-return ISA mode.

## Late-tail comparison and evidence reuse

The prior capsule supplies the complete small word sets and fixed 62 binary32
words: 842 words total. Its ZIP and family-member hashes are verified. We reuse
their already verified native prefix outputs, including harmless zero padding;
the new mathematical construction replaces the two padding terms with the tail.
Every r=0..2n and context is covered, yielding 146,752 composite late queries.
Native tail tables and both cut decoders agree, and all frozen word signatures
are distinct. This is not new replay of the old native prefix campaign.

The growing-family hand argument gives n bits across the prefix cut before an
unknown tail, versus ceil(log2(n+2)) final bits. For p24/n21 that is 21 versus 5
over the FULL mathematical family. The finite late run checked only 62 selected
words, so it directly distinguishes 62 functions, not all 2^21. The fully early
7/4 case above has complete 128-prefix coverage and does not rely on an unknown
effective terminal threshold.

## Controls and interpretation

The forward packed-word control retains the entire binary word. The reverse
control computes a final cut with counters, but requires separately paid external
reverse access. Tests cover every small word/cut, wrong bit order, malformed
lengths/bits, repeated-access traps and invalid packed states. Neither routine
claims fixed hardware instructions or measured Python memory.

A separate HAND control, not executed here, uses two forward source passes:
first obtain total ones T, then locate the last prefix with
i+prefixones(i)<=n+T-r. It uses small working counters but pays rereading or
regeneration. If operands remain accessible, waiting for the actual incoming
state and doing one ordinary replay is also mandatory. Early preparation may
trade latency for more work; these examples do not establish a profitable trade.

The general forward-state lower bound is an application of established
streaming/one-way counting to this native arithmetic family. It is not a new
communication theorem or proof of typical network difficulty. The finite bounds
are small, and a descriptor crossing the fixed 512-byte result-vector interface
may cost an entire transaction regardless of its logical bits.

Hosted verification used Python 3.12.16 standard library only. Tests took 0.08 CPU /
0.14 wall seconds and 16,904 KiB maximum RSS; the native probe took 1.90 CPU /
1.94 wall seconds and 23,020 KiB. These are verification resources, not modeled
hardware or simulator timing. Complete four-file evidence is 32,766 bytes and
the complete compressed log is 35,125 bytes. No local numeric run, new model,
weights, dependencies, engine change or submodule pin update occurred.

The evidence supports a specific distinction between final information and
causally maintainable information. It establishes no PhD novelty, neural quality,
device energy saving, simulator speedup or general-purpose native observer.
