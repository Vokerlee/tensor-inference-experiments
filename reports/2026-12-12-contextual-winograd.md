# A source representation's contract depends on the later computation

The existing base word-window preserves its admitted later scalar integer
queries. It does not promise raw BF16 recovery or a transform before those
queries. This experiment constructs two sources with byte-identical base
payloads and maxima but different codes after a complete Winograd input
transform. It checks which declared arithmetic preserves that distinction.
This is a compatibility counterexample, not a new convolution optimization.

## Fixed protocol and semantics

All 114 cases were fixed before implementation: signs ±, `k=8,...,26`,
`delta=2^-k`, and the three BF16 values `1/2-2^-9`, `1/2`, `1/2+2^-8`.
The main witness uses `k=12`, last value `1/2`; the analytically predicted
robust range was `k=10,...,20`. Every boundary/control case is retained.

Each source is the complete 4×4 tile `D=d e0^T`, where
`d=(1,0,±delta,last)^T`. Values are normal BF16 or zero. The real source
maximum is one. Existing `bf16_query_window.encode` stores the complete
16-value cell with its actual header. The query-only base is tested; a
lossless escape view is a different representation.

The transform is `T D T^T`, with rows of `T` equal to `(1,0,-1,0)`,
`(0,1,1,0)`, `(0,-1,1,0)`, `(0,1,0,-1)`, from
[Lavin and Gray, Section 4.1](https://arxiv.org/pdf/1509.09308v2).
Each addition/subtraction rounds separately to either FP32 or BF16.
The resulting maximum uses **all 16 outputs**. Integer quantization uses
`scale=RN32(amax/127)`, `ratio=RN32(value/scale)`, nearest-even integer
rounding and symmetric clamp; the all-zero case returns zero codes.
Changing transform precision changes the declared reference computation.

## Result and limiting cases

The complete 57 minus/plus source pairs have identical base payloads and
headers. Their admitted containing source queries agree with queries of
the decoded base values in all 114 cases.

| Last source value | FP32 transform: differing minus/plus codes | BF16 transform: differing codes |
|---|---|---|
| `1/2` | `k=8,...,23` | None in the tested range |
| `1/2-2^-9` | `k=8` | `k=8` |
| `1/2+2^-8` | None in the tested range | None in the tested range |

For the main case, the last nonzero transformed position has code **−63**
for the minus source and **−64** for the plus source with FP32 transforms.
Both base-decoded sources yield −64. The raw BF16-transform control also
yields −64 for both signs. The full 2D transform is checked; this result
does not ignore other outputs when determining the maximum.

For the central boundary, FP32 distinctions disappear at `k=24,...,26`.
The lower-neighbor control at `k=8` also gives a BF16 distinction. Thus
BF16 intermediate rounding is not a general compatibility repair. The
observations neither estimate occurrence rates on neural activations nor
bound final convolution, network or task error.

## Verification and reproducibility

Hosted [run 48984275599](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48984275599)
at source `74ffa7db9bd0723d84e6a0554319630cd78ee1a3` passed seven tests.
An independent standard-library rational oracle uses literal matrix products,
explicit nearest-even binary rounding and separately reconstructed codec
words. It exactly reproduces all 456 transformed-output records, including
scale/ratio words and integer codes. It imports neither the producer nor
NumPy nor the codec implementation. Tests also reject missing cases,
changed source signs, payloads, scales and transposed output words.

The initial run failed in the corrupted-scale fixture, after the producer
and independent replay had succeeded. Its complete log and source remain
available alongside the corrected success. See the
[complete evidence and manifest](statistics/2026-12-12-contextual-winograd/README.md).
All code/report cases and negative controls are preserved; no filtering or
new model download was used. Hosted time is not accelerator time or energy.

## Consequence for further work

Correct scalar-query preservation does not imply preservation after a new
mixing transform. A later consumer's arithmetic and query family must be
part of the representation contract. An implementation can retain a
different view, pay for recovery, or adopt and validate an approximate
consumer contract. The lost distinction cannot be recovered solely by
reinterpreting the same base bytes.

The next substantive question concerns composing and deriving such
contracts with paid observations and legal recovery. Another sweep of this
constructed example would not establish a general apparatus. This result
does not prove novelty of transform/quantization noncommutativity and does
not establish neural accuracy, controller usefulness or physical savings.
