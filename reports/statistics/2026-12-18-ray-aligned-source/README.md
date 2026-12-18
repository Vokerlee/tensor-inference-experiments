# Packet gain fitting and reachability after RMSNorm

This study tests a source-only correction for already encoded
activations. Each K256 packet keeps its original INT4, INT8,
E2M1 or E4M3FN codes. While the source and codes are both
available, the producer fits a gain in the range [3/4, 5/4] from
their dot product and the decoded squared norm. Applying that
gain to the existing packet's dequantization scale preserves
its integer products under a packet-wise scale boundary.

The inputs are six captured Wan convolution inputs under each
of two equivalent lowerings, and 48 captured GEMM rows. Four
formats give 240 input/format cases. Each matrix is fixed and its
weights are already decoded in the study. Wan retains both
consecutive N128 output panels under a common normalization
of the operands across its two lowerings. The RMSNorm applied
to both domains here is a diagnostic continuation. The comparison
uses the original activations with the same fixed map and
the same bias as the reference. Binary64 products are used to
verify the algebra for the replay.

## What this correction can achieve

The gain minimizes the packet source residual over a finite
dyadic menu containing one. The second post-product calculation
in the audit independently verifies that applying the gain to
the old packet's partial vector is equivalent to rescaling the
decoded source terms before multiplication. A deployment needs
a packet scale on the independently accumulated result. A
reduction that combines differently scaled packets before any
dequantization has different constraints. Moment formation,
scale selection and gain representation also have costs. A
separate packed gain field would use four or six bits per packet
for the tested menus. A scale format that already carries
the gain could account for it at the existing boundary.

With six fractional bits, the median relative RMS error after
the receiver changes as follows, relative to the unchanged-code
baseline. Row counts refer to strict changes in measured output
error, after disregarding differences smaller than $10^{-16}$
in squared relative error.

| Fixture and format | Median RMS ratio | Better / worse |
| --- | ---: | ---: |
| GEMM INT4 | 0.9864 | 32 / 16 |
| GEMM E2M1 | 0.9784 | 43 / 5 |
| Wan implicit im2col INT4 | 0.9783 | 6 / 0 |
| Wan Winograd INT4 | 0.9777 | 5 / 1 |
| Wan implicit im2col E4M3FN | 1.0076 | 1 / 3 |
| Wan Winograd E4M3FN | 0.9870 | 3 / 2 |

Every fitted gain keeps or improves the source residual within
the numerical comparison tolerance. Acting through a fixed matrix
and normalization can change the error ordering. In GEMM E2M1
the measured passes at 1/16 rise from 25 to 28 of 48. Both gain
menus leave INT8 unchanged in these captures.

The observer also tries a common positive scaling of the augmented
reference direction in the proof. A static weight norm bound,
the source residual moments and the existing native output norm
bound its normalized angle. This calculation uses no realized
reference or upstream error. It applies after the native result
exists. On the captured GEMM E4M3FN at 1/32 the six-bit gain
raises certified passes from five to eight of 48, through its
effect on the source radius. The extra ray alignment adds zero
decisions across the tested tolerances. The Wan spectral observer
admits zero cases at the tested 1/8 through 1/128. In particular
realized Wan INT8 has seven passes at 1/16.

## When gain tuning cannot reach the target

Keeping all codes fixed confines possible linear outputs to the
span of their packet partial products and the bias, even if the
gains are allowed arbitrary real values. RMSNorm preserves this
subspace. Projecting the normalized reference outside it gives a
lower bound on the error of any gain choice. The audit evaluates
the floor with a numerical margin. The bound is exact for the
relaxation that allows any preactivation in the subspace and uses
positive normalization epsilon.

At 1/8 the floor rules out all 24 Wan INT4 and E2M1 cases.
At 1/32 it rules out all 48 Wan cases across the four formats,
and all 96 GEMM INT4 and E2M1 cases. These are failures of this
fixed-code correction family in the tested samples. A method
requiring the tighter target for those cases must expand the
reachable subspace or change the reference contract. Examples
include changing activation codes, using another convolution
representation, or adding a separately computed residual direction.
The floor uses the archived reference and diagnoses capability.
It is not the causal error observer above.

## Verification

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50215245039)
checks 3,654 integer-gain and reachability controls, 240 native
input/format cases and 720 decoded paths. The
[first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50214952270)
agrees in all overlapping discrete decisions. The maximum absolute
discrepancy across the 3,324 overlapping continuous fields is
$1.43\times10^{-14}$. The [manifest](index.json) binds 186
source and input objects and both hosted logs. The outputs quantify
normalized error, capability, and candidate metadata. They are
software replay results, without device latency or energy data.
