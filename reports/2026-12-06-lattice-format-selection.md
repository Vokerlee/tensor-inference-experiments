# Integer source-error gates work, but their cost weakens the gain

A proxy gate between integer-microfactor FP4 and ordinary POT5 lowers complete
model logit error slightly versus fixed integer FP4 on two100-input sets. It
requires about1.8% more proposed source bytes, three source encodings instead
of one, and additional integer score work. A conservative source-error
certificate does not improve the complete-model error over fixed FP4. These
are useful controls, not established target-energy improvements.

## Fixed gates and their exact guarantee

Let beta be the current K256 binary anchor containing the maximum magnitude
within120beta, and u=x/beta the normalized original source vector. The FP4
candidate is an integer vector a with magnitude at most120. Ordinary POT5 has
a binary scale8beta and integer codes q5; let b=8q5 on the same fine lattice.
Both candidates are rounded directly from the original source. Let r=RNE(u)
and h=u-r, so each component of h has magnitude at most1/2.

Define D0=sum((r-a)^2-(r-b)^2) and B=sum(abs(a-b)). The true normalized source
squared-error difference is D=D0+2h·(b-a), hence abs(D-D0)<=B. The proxy chooses
FP4 when D0<0. The conservative rule instead requires D0+B<0; otherwise it uses
POT5. Ties use POT5. The latter certifies a smaller ideal source SSE for every
selected FP4 group relative to POT5 on identical inputs. It does not bound
receiving error, guarantee task quality, or compare against nonbinary linear5.
This is a standard rounding/triangle-inequality construction, not a new theorem.

Both rules were fixed before model data. There is no activation calibration,
label score, layer schedule or extra receiving GEMM. All branches use one
ordinary expanded INT8 product per K256 group and binary source retirement.
The reference uses INT64 score arithmetic; small bounded integer units are a
separate proposed implementation. Original-source POT5 rounding is preserved:
coarse codes are never obtained by incorrectly rounding an already rounded r.

## Complete-model results and strong controls

Both MLP projections change in36 layers of ConvNeXtV2, representing93.40745%
of mathematical matrix/convolution MACs. Checkpoint, preprocessing, original
1000-class head, fixed W8, inputs and native outputs match the
[fixed-format controls](2026-12-06-integer-microscale-vision.md). The two100-image
sets are disjoint reused exploratory samples; the ten-image pilot overlaps the
first. Correctness counts do not establish population accuracy.

| Source case | First100 correct / native agreement | First100 logit L2 | Second100 correct / native agreement | Second100 logit L2 |
|---|---:|---:|---:|---:|
| Native | 79 /100 | 0 | 83 /100 | 0 |
| Direct linear5, FP32 step | 80 /96 | 0.213081 | 82 /95 | 0.204153 |
| Fixed integer FP4 | 79 /95 | 0.182219 | 84 /97 | 0.178656 |
| Integer SSE proxy | 80 /96 | 0.175550 | 84 /96 | 0.168287 |
| Conservative source certificate | 78 /96 | 0.190440 | 83 /93 | 0.181036 |

The proxy reduces mean logit L2 by3.66%/5.80% versus fixed FP4, but prediction
agreement is not uniformly better. The conservative gate gives4.51%/1.33%
larger mean error than fixed FP4, despite its valid source-local guarantee.
This does not contradict the guarantee: receiving weights, local error
directions and later nonlinear network transformations remain outside it.
The pilot has the same qualitative mean-error ordering.

## Cost ledger

Per100 inputs, each gate observes1072512000 source values and performs
3217536000 encoding visits, versus1072512000 for fixed FP4. It adds
2145024000 small integer residual subtractions,2145024000 square-table lookups,
1072512000 absolute differences and3201351300 logical reduction additions,
plus5394900 group comparisons. Three full reference candidate arrays are not
an implemented streaming frontend; neither these counts nor CPU runtime are
target cycles or energy. A fused implementation may share work but must price
its actual logic and prove that its decisions are unchanged.

The proxy selects FP4 for4308520/4312607 of5394900 groups (about79.9%). The
certificate selects3190123/3196296 (about59.2%). Both add one mode byte per
group. Proposed source layouts are574464867/574431749B for the proxy and
575692309/575661850B for the certificate, compared with564274200B for fixed
FP4. Thus adaptivity increases source inventory about1.8%/2.0%, respectively.
Both are still about3.1–3.3% below linear5, whose nonbinary output-step service
is distinct. None of these inventories is emitted packet traffic.

All policies retain5394900 integer row/group products and416179814400
mathematical MACs in selected layers. No source selector runs a second receiving
product. Metadata ports, ranges, retained input, candidate/score units, decoding,
result scaling and finite buffers must still be paid for. A fixed format can
therefore remain preferable even when a source-error gate improves a metric.

## Verification and interpretation

The97-test combined suite passed before the adapter correction;28 focused tests
passed afterward, including four added forwarding regressions. Independent
small cases check the rounding-uncertainty bound, a proxy ranking reversal,
tails, zeros and direct original-source rounding. Artifact audits reconstruct
W8, verify historical source blobs, output hashes/metrics and declared static
encoder/score costs. They do not reconstruct every hidden activation or gate.
The initial failed harness report is preserved separately and supplies no new
policy result. The [2.65MB capsule](statistics/2026-12-06-lattice-format-selection/README.md)
retains all complete outputs/counters, failure evidence, logs and matched controls.

The simple source certificate is a useful correctness building block, but does
not by itself select a better network result. The proxy's modest gain needs a
cheaper shared frontend or an actual charged hardware advantage before it is a
strong optimization candidate. Generic source-error selection and hierarchical
scaling are established; neither this control nor its bound is claimed novel.
