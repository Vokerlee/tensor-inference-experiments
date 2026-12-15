# Exact late-budget precision state: complete first-run verification

A retained state containing conversion IDs and source-error counters passed the
complete frozen client: 43 blocks, 8,320 source values, 58,240 fresh code answers,
14 two-block allocation problems, all 686 precision pairs and 1,240 budget
points. The independent audit rejected all eight prescribed corruptions.

[Run 49545050179](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49545050179),
job `152543999826`, attempt 1, source
`a3be480cef4a433630d5988904f636b2c69b172d`.

## Reference and scope

For each finite BF16 source block, its actual positive maximum `A` is known.
At width `b=2..8`, the reference is fresh nearest-even integer quantization:

```text
q_b = 2^(b-1) - 1
Q_b(x; A) = nearest-even(q_b * x / A)
reconstruction = (A / q_b) * Q_b
E_b = sum((x - reconstruction)^2)
S = sum(x^2)
```

Normalization, reconstruction and error arithmetic are exact real operations.
The state supports later absolute budgets `E_b <= beta` and relative budgets
`E_b <= rho^2 S`. It does not specify native FP32 scaling, target integer
instructions, receiving-matrix error or neural task quality. A raw BF16
fallback is not retained. All-zero blocks have a separate checked bypass.

The corpus includes 24 groups from three saved ConvNeXtV2 local inputs, four
sampled spatial rows each, from one frozen image. Stored FP32 values undergo
an explicitly checked BF16 preparation. This is not a new whole-network
trajectory. Sixteen deterministic stress groups cover tiny subnormal through
maximum finite headers; three further groups implement a late-choice witness.
No models or weights were downloaded.

## Retained construction

All seven codes are acquired for the error profile. Their sum plus 247 is a
nine-bit ID, decoded by a shared 495-slot table. Its eight-byte rows contain
seven signed code bytes and a validity byte: 3,960 bytes in this reference
layout. The monotone joint code family makes this ID sufficient; it differs
from the earlier 465-region labelling.

For `A = 2^e * m/128`, sources below `2^(e-8)` have zero codes at every width.
One exact tail-energy counter serves all seven errors. The remaining source
values use seven bounded integer residual-square counters and one source-energy
counter. The maximum word and counters are actually bit-packed; late queries
read only the retained files, count and static table.

The producer wrote every retained block before late decoding. The independent
auditor imports neither candidate nor producer. It regenerates source
associations and BF16 preparation, uses integer nearest quotients and direct
source SSE, independently unpacks every field and checks the complete table,
all code answers, profiles, work ledgers and allocation decisions. Parser
controls additionally exercise invalid IDs, padding, truncation, field overflow
and nonfinite preparation.

## Recorded state and acquisition cost

| Example | Complete retained bytes | Raw BF16 bytes |
|---|---:|---:|
| First saved row, 256-value group | 361 | 512 |
| First saved row, 128-value group | 216 | 256 |
| Maximum-exponent stress, 256 values | 393 | 512 |
| Maximum-exponent stress, 128 values | 248 | 256 |

Across the mixed prescribed corpus, retained block data occupy 12,294 bytes
versus 16,640 raw bytes. These counts include profiles and maxima but exclude
the shared 3,960-byte decoder table, program storage, transport headers and
working buffers. They are logical retained sizes, not physical SRAM, peak
memory or energy measurements. The original source group survives until its
maximum is final, and a compressed write can overlap that buffer.

The recorded encoder performs 40,887 bulk code evaluations, residual products,
residual squares, counter additions and sum-ID additions in their respective
ledgers. It also performs 5,841 bulk source squares and 2,479 tail squares,
plus alignment, scans, packing and decoder work. Python `Fraction` internals
and target implementation costs are unpriced. Error statistics are substantial
additional work compared with conversion-only retention.

Raw16 is a strong alternative: it can retain the source and answer future
queries by scanning later, without permanently storing these profiles. An
early-known width can be cast directly. Code-only nine-bit storage has a
cheaper acquisition alternative based on the earlier local classifier. Nested
eight-bit codes change the numeric contract; the older eleven-bit carrier
supports a larger scale family. The saved block records retain these comparison
sizes and the code-only classifier work rather than forcing identical metadata
onto every baseline.

## Later choices and the cheap maximum-only control

Each paired client contains a complete 384-value source row. All 49 width
pairs are evaluated under a total source-SSE budget and a declared logical bit
cost. Every distinct-error endpoint and intervening budget region is checked,
with deterministic cost/width tie rules. Both absolute and relative decisions
are verified. This is a finite allocation reference, not a new allocation
algorithm or an energy-optimal hardware policy.

The two synthetic continuations reproduce the predicted different optimal
first choices at budget 4: `(3,2)` versus `(2,2)`. Later information can thus
matter under this exact global-allocation contract.

The simpler maximum-only bound `n*A^2/(4*q_b^2)` is also recorded and checked.
For the first saved row at its smallest feasible recorded error endpoint,
exact profiles admit `(8,8)` while the maximum-only control refuses. At the
largest tested budget, the exact selector chooses `(2,2)` with logical cost
768 bits; the conservative control chooses `(4,3)` with cost 1,408 bits.
These are individual recorded cases, not a population improvement rate.
Whether their benefit pays for profile acquisition remains unresolved.

## Evidence and limits

The [complete evidence directory](statistics/2026-12-15-late-budget-precision)
contains the original hosted log, index and ten-member ZIP: all source words,
packed IDs, metadata, table, codes, profiles, all plans/budgets, controls and
audit. The capsule is 99,949 bytes, SHA256
`259d234f99f4646e34c93e1588d636546b9f53b1eef11a5e43d00032649d8784`.
Local extraction checked transport integrity and read recorded fields only;
the numerical verification ran on hosted CPU.

Producer wall time was 2.05 seconds with 26,168 KiB maximum RSS; the auditor
used 0.71 seconds and 32,444 KiB. These are host resources, not device latency
or energy. The gate establishes this finite construction's correctness and
retained size. Native arithmetic, legal hardware scheduling, useful total
cost, scientific priority and a general dissertation contribution remain open.
