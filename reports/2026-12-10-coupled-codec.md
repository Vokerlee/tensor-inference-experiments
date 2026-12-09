# Finite rounding coupling against a strong paired-code container

The tested covariance-credit controller does not justify promotion on the
preserved LTX inputs. It saves **0.436–0.443% / 0.613–0.620%** of aligned
container bytes against canonical RNE with the same codec, but its expected
guided-input squared error is **1.626 / 1.672 times** RNE. A pre-coin local-error
guard reduces that byte saving to **0.028–0.041% / 0.048–0.053%**. The two
figures in each comparison denote separate/shared POT scales. All seven
controls fail the prespecified 1% byte-saving plus no-worse-local-error gate.

## Inputs and comparison contract

Reuse all twelve original hash-bound captures from LTX-Video 0.9.7-dev,
revision `2101082f5eb5540770a2df43747feadb6f69b889`: steps 0/49, blocks
0/23/47, self-attention output and final FFN projection inputs. Each capture
has two matched CFG branches, 128 consecutive token rows and K4096 or K16384.
The original configuration uses nine frames, 256-square resolution, guidance
3, fifty denoising steps and seed 247019. Branch 0 is unconditional and branch
1 conditional, as recorded by the capture implementation.

There are 61440 paired K256 groups per scale mode. They are repeated policies
on the same twelve inputs, not independent prompts or full generated videos.
No model weights, new captures, downloads or model executions are involved.

The local quantity is the squared norm of the error in `-2*x0 + 3*x1`, where
`x0,x1` are the two current activation vectors. It is not the final guided
denoiser prediction: internal branches have later nonlinear operations and
different downstream Jacobians. It is not a receiving-weight or task metric.

## Implemented finite controller and controls

Each scalar uses containing POT-scaled E4M3FN endpoints, with upward probability
`P/256` obtained by half-up rounding of the adjacent-grid probability. These
finite probabilities can be biased. Marginal counts include 256 and therefore
need nine-bit storage or an explicit deterministic-endpoint flag. All stochastic
coupling controls share these finite scalar marginals.

For two counts `P0,P1`, the joint-upward count lies between
`Rminus=max(0,P0+P1-256)` and `Rplus=min(P0,P1)`. A single uniform byte realizes
any feasible integer joint count without rejection. For a fixed signed linear
combination, common rounding maximizes covariance and minimizes its local MSE
within this scalar-pair family. This is established coupling mathematics.

The controller starts at that common law and spends covariance credit on
coordinates where reducing the joint count increases scalar code agreement.
Unscaled FP8 gap products are powers of two. Aligning them within each K256
group gives exact integer weights with relative exponent span at most 28;
the common product of the two source scales cancels. Downward-rounded spending
keeps every group's covariance contribution nonnegative relative to independent
finite SR. The largest tested extreme multiplied credit is
287104476249063424, below 2^60. No receiving GEMM or full weight Gram is used.

Controls are canonical RNE; independent finite SR; common rounding; unrestricted
scalar-agreement coupling; budgeted coupling; a sorted equal-profit covariance
oracle; and budgeted coupling with the additional RNE guard. The sorted oracle
maximizes scalar agreement in this restricted family, not encoded byte saving.
The RNE guard computes both local expected errors before fresh coins and selects
RNE on unfavorable groups. It changes their marginal law and uses floating-point
diagnostics; the exact fixed-SR-marginal proof does not become an RNE or receiver
certificate. Its additional linear work is a cost.

Coordinating error covariance is already covered by
[CoSR](https://arxiv.org/html/2612.10972v1), while
[Diff4Diff](https://arxiv.org/html/2611.36272v1) treats paired activation errors
and downstream branch differences. Distribution-constrained compression with
limited randomness also has substantial
[prior theory](https://arxiv.org/html/1411.5767v2). The paid finite-container
objective requires a specific comparison; these experiments establish neither
its novelty nor a practical new quantization method.

## Strong codec and actual alignment

Codes are actual native E4M3FN bytes with canonical zero. Both RNE and all
candidates use the same lossless sizing rules: RAW256; a 32-byte zero mask;
sixteen-lane grouped widths with four-bit width headers; preceding-token
COPY, XOR widths and signed-delta widths; and cross-branch COPY, equality mask,
XOR widths and signed-delta widths. Temporal references reset every sixteen
token rows. Source-code deltas are ordinary compression controls, not new work.

Each paired vector pays two four-bit mode fields and two signed-byte POT scale
exponents. A sixteen-pair cohort therefore has a 48-byte planar header, rounded
to 64 bytes. Cohort bodies are separately rounded to 64 bytes. Four fixed PRNG
seeds supply actual packet sizes; no ceiling of a mean is substituted for an
expected aligned size. Seed ranges are pilot observations, not population
confidence intervals or exact expected-rate bounds. Representation fallback
always preserves the same realized codes.

This is a **container sizing model**, not an executable encoder/decoder.
RNE's total aligned sizes are 23505472 and 23421120 bytes in the separate/shared
modes. These compressed controls already include the useful temporal and
cross-branch structure; a raw-byte comparison would overstate the increment.

| Policy | Separate scales: bytes saved / expected SSE ÷ RNE | Shared scale: bytes saved / expected SSE ÷ RNE |
|---|---:|---:|
| Independent finite SR | −5.351…−5.332% / 2.335 | −5.473…−5.441% / 2.335 |
| Common rounding | −0.106…−0.098% / 1.145 | −0.077…−0.057% / 1.145 |
| Unrestricted scalar equality | 0.454…0.465% / 1.634 | 0.632…0.639% / 1.680 |
| Covariance budget | 0.436…0.443% / 1.626 | 0.613…0.620% / 1.672 |
| Sorted scalar-equality oracle | 0.453…0.464% / 1.627 | 0.631…0.638% / 1.672 |
| Budget + pre-coin RNE guard | 0.028…0.041% / 0.989 | 0.048…0.053% / 0.991 |

The RNE guard admits 5548/4699 of 61440 groups and lowers aggregate expected
guided-input SSE by 1.134%/0.935%. That small local improvement does not imply
inference quality. Scalar agreement and complete variable-length packing have
different objectives: the scalar oracle does not optimize the full codec.

## Hardware scope and decision

The native multiplier still receives two decoded K256 vectors and returns
128 FP32 values per N128 panel. Compression does not reduce its decoded ports,
MAC count or result payload. Current paired statistics, buffering/reordering,
an eight-bit-by-eight-bit or endpoint-aware count product, one group division,
RNG, packing/unpacking and metadata are paid costs. Without deterministic
endpoint special cases the count product has nine-bit operands. Common coupling
uses 256 fresh random bytes per paired group under the ideal independent-byte
contract; generation and delivery are not free. Shared PRNG pilot seeds do not
establish a physical random generator or complete-trajectory law.

The 64 MiB general memory is on-chip. Pair availability, source lifetime, the
shared 2 MiB argument memory, weight reuse and decoder service remain physical
constraints. INT8 variants are possible proposals, not the measured FP8 mode.
Neither these bytes nor the host run duration measure NPU timing or energy.

Park this concrete controller on this corpus: the guarded storage increment is
too small before any controller cost. This does not reject every coupling law,
a genuinely codec-optimal controller or another workload. It also does not
justify another model/seed sweep without a changed mechanism and payoff case.

## Reproducibility and checks

The [statistics capsule](statistics/2026-12-10-coupled-codec/README.md) preserves
all twelve original archives, source hashes and public source bindings, all
favorable/unfavorable calls and four pilot seeds. Exact tests cover 198147
boundary/interior joint laws, 67011 normalized BF16 atoms, extreme uint64
counters and independently counted codec cases. A separate producer-free
Torch/four-outcome/width-table audit replays all 122880 source/mode vectors
and all 6881280 sampled branch-vector body counts. Its integer covariance
checks have no numerical tolerance; float64 expected-error diagnostics have
explicit replay tolerances.

The portable capsule verifier initially exposed a signed/unsigned NumPy tally
type mismatch, corrected by using unsigned counters throughout. A second check
found that its naive `+=` aggregation differed by one binary64 step from the
producer's built-in `sum`. Reproducing the original reduction retains the exact
equality check. Both failed receipts are preserved with successful verification;
no numerical acceptance criterion was relaxed. No run encountered memory
pressure or OOM.
