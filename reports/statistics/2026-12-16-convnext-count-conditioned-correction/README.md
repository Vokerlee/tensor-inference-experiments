# Count-conditioned correction on frozen ConvNeXtV2 banks

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49695321627) checks three fixed N96/K384 MLP receiving matrices and four saved spatial activation rows per bank. Each of six carrier policies merges one of the late same-scale INT4 code pairs while keeping the other exact format queries. The reference is the exact same-scale decoded INT4 product. The output contract is an imposed clamped L2 normalization. This measures the additional error of shortening the carrier and the effect of its correction, with fixed headers and no changed model trajectory.

## Sparse masks on saved activations

Of 72 captured row/policy cases, 53 had no ambiguous coordinate. The other 19 had one to four. Their sparse correction consumes 28 active column reads per output lane across all cases. For groups of 8, 32 and 128, the count-tail methods require 56, 54 and 46 prefix-table reads per lane, respectively, and never require fewer entries than the sparse method on any nonempty mask in this population. These are logical reads of possibly different data layouts. They are not SRAM transactions.

For the 19 nonempty masks, numerators below are counts out of 19. `Actual` compares the candidate with the exact reference. `Certified` requires the entire enclosing ball to satisfy the tolerance and stay outside the clamp.

| Method | Actual at 1023/1024 | Certified at 1023/1024 | Certified at 399/401 |
|---|---:|---:|---:|
| Raw output, exact mask bound | 6 | 1 | 17 |
| Exact mask midpoint | 17 | 13 | 18 |
| Count midpoint, groups of 8 | 4 | 0 | 7 |
| Count midpoint, groups of 32 | 2 | 0 | 1 |
| Count midpoint, groups of 128 | 2 | 0 | 0 |

The three count-tail variants agree on the certificate counts shown here. At the stricter cosine 65535/65536, the actual raw output passes four cases and the exact mask midpoint passes zero, with zero certificates for both. The midpoint minimizes coordinatewise worst-case error over its box. It can worsen the angular error of a particular admissible source. The 53 empty masks pass exactly and take no correction.

## Table cost and dense stress

At each row and group sign, the exact count interval uses the sum of the largest active-count positive or negative coefficients. If only counts are known, these columnwise extremes are sharp for that information. Mask uncertainty and the enclosing L2 ball can weaken the final angular certificate. The rounded count table uses the next stored power-of-two count or the group endpoint. Its upper tail always bounds the exact count tail. Row maxima are a further relaxation. The exact table holds 73,728 nonzero-count entries per N96/K384 bank, or 294,912 bytes in an FP32-equivalent layout. The sparse stored-column baseline is 147,456 FP32-equivalent bytes. No exact FP32 representation of prepared sums is assumed.

The six separately constructed stress cases have 96 or 382 ambiguous positions with fixed containing scales. For three 382-position cases, groups of 128 use six count-table reads per output lane per case versus 382 column reads. None of the tested methods certifies any of the prescribed cosines on either stress family. This includes the exact mask midpoint. The study identifies a throughput opportunity when dense correction can be tolerated. It does not show that the tested count pooling yields such a tolerance guarantee.

The independent auditor checks all 78 cases and rejects four corrupted controls. The first run stopped on an omitted transitive reader. The second producer completed and the independent auditor stopped on a missing archive-root import; its producer records match the successful run byte for byte. The [index](index.json) contains all thresholds and costs, input commitments and both preliminary logs. There is no measured device energy, native latency, activation feedback, or verified finite-word table implementation.
