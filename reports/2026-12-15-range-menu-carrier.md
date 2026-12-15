# Finite current-range precision menu: complete packed verification

The first frozen hosted run passed the complete normalized BF16 corpus:
278,784 scalar cases, seven requested widths per case, 465 descriptor regions,
836,352 positive recoding checks and eight corruption rejections. These are
constructed finite cases, not independent neural inputs or quality measurements.

[Run 49536308819](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49536308819),
job `152513392324`, attempt 1, source
`5431be938caf7e21e066d71380b0ec37a7410996`.

## Numerical contract

For a finite BF16 source value `x`, the positive current maximum `A` is
supplied exactly. The requested integer code at width `b=2..8` is

```text
q_b = 2^(b-1) - 1
Q_b(x; A) = nearest-even(q_b * x / A)
```

Normalization is exact real arithmetic. Each width uses its own range-fitted
scale. This differs from deriving coarse codes by shifting an existing master
integer. Native scale rounding, FP32 division and nonlinear network behavior
are outside this gate. A zero maximum has a separate zero-block bypass.

The retained-state decoder receives a class ID and a late width query. A second
path receives the unchanged signed master byte and its two-bit continuation.
Neither late decoder reads the original source or recomputes its target code.
Actual reconstruction still needs `A` and the selected scale.

## What was independently checked

The corpus contains 128 normalized positive maximum headers and every prescribed
covered BF16 word in binades -8 through 0, with signs and zero. The producer
first writes all retained payloads, then answers late queries from those files.
Fresh source-based validation occurs separately.

The auditor imports neither candidate nor producer. It uses signed integer
nearest-even quotients, an integer common-denominator boundary construction and
bitwise unpacking. It checks every descriptor region and endpoint, case key,
retained value, seven-code answer, control record and work ledger. Omitted,
duplicated, malformed or reassociated evidence is rejected.

At normalized maximum word `16382`, the recorded 2,303 scalar cases contain
399 distinct joint-code classes and a three-class master fibre. This finite
header alone excludes an eight-bit independent fixed scalar carrier for the
declared menu. The explicit three-way-fibre control excludes one continuation
bit when the original master byte must stay unchanged.

The general normalization reduction and arbitrary-domain counting arguments
remain analytical results; the finite gate does not mechanically prove them.

## Packed evidence and work

| Complete corpus payload | Bytes |
|---|---:|
| Replacement class IDs, nine bits each | 313,632 |
| Unchanged master bytes | 278,784 |
| Separate two-bit continuations | 69,696 |
| Full source-bound 16-byte records | 4,460,544 |

Every packed value is independently decoded. The comparison is between a newly
labelled nine-bit representation and a literal original-byte-plus-continuation
layout; it does not pretend that the ninth bit is a native matrix operand.

The encoder records 278,784 master-code evaluations and 278,784 additional
normalized ratios. Local search performs 226,606 ordered boundary queries and
337,889 Python relation tests. The branch histogram is:

| Ordered boundary queries per value | Cases |
|---|---:|
| 0 | 68,806 |
| 1 | 193,350 |
| 2 | 16,628 |

These are source-level reference counts. The current implementation uses
`Fraction`; an exact small-integer comparator implementation is not supplied.
Descriptor construction, lookup tables, maximum acquisition, packing and
reconstruction all require work. The serialized reference descriptor occupies
151,312 bytes; it is not a measured hardware allocation.

For a logical K256 row, packed nine-bit IDs occupy 288 bytes; unchanged master
bytes plus two-bit continuation occupy 320 bytes; raw BF16 occupies 512 bytes,
before common maximum and other metadata. Transaction sizes, bandwidth and
decoder ports determine whether these payload differences are useful.

## Strong comparison boundaries

Raw BF16 retains all source information. The older eleven-bit carrier supports
a stronger family of future scales. A single width known before encoding can
use ordinary direct quantization without retaining the whole menu. Trained
nested/shifted code families change the numerical contract and can be better
practical alternatives; they are not refuted by exact fresh-code collisions.

The current maximum must already be known. This construction removes neither
its initial source lifetime nor the data needed for an unquantized BF16 fallback.
It also does not preserve arbitrary later scales. No target-native INT mode,
FP8 conversion equivalence, matrix-output quality or energy benefit is assumed.

## Reproducibility

The [complete evidence directory](statistics/2026-12-15-range-menu-carrier)
contains the original hosted log, index and an eight-member ZIP with all
scientific outputs. The capsule is 976,063 bytes, SHA256
`80c810deeeb10ec42c7f324b825fee095fe8a9d094ff091d511162ddcdf72161`.
The index binds source hashes and the independent audit. Local extraction
checked transport integrity only; the numerical audit ran on hosted CPU.

Producer wall time was 12.23 seconds with 45,652 KiB maximum RSS; the auditor
used 1.85 seconds and 42,292 KiB. These are host resource records, not target
accelerator latency or energy. No models, weights or numerical packages were
downloaded for the gate.
