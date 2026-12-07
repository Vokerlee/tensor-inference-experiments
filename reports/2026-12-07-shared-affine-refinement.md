# One affine normalization improves the measured sparse-refinement frontier

On the same twelve frozen C512/O512 operators, a shared affine-normalized
half-step refinement reduces pooled squared output error22.29% against current
zero-point8 and8.79% against the previous two-DIV hybrid. It also halves
source divisions and reduces sparse correction steps40.47%. Affine correction
vectors increase16.73%, and three cases slightly worsen against the older
hybrid. This is a useful candidate for complete-network testing, not yet a
hardware energy or novelty result.

## Exact coarse query and a different fine query

Each current K256 row observes a zero-containing range. Its containing FP32
step S is the upward-rounded range width divided by255. The integer zero
point z is the clipped nearest-even value of minus the lower endpoint divided
by S; the signed center is c=128-z. A zero row uses z=128.

The new source normalizes each value once: v=FP32(x/S). A signed12-bit
round-to-odd carrier j=RTO(8v) preserves two integer queries:

- Coarse q0=clip(RNE(j/8)+z,0,255)-128 represents S(q0+c).
- Fine q1=RNE(j/4) represents (S/2)q1.

RTO truncates toward zero and sets its least significant bit when discarded
bits are nonzero. The established carrier helper now explicitly admits the
required bounded domain. Coarse codes, scale bits and centers match the old
DIV/RNE affine8 encoder exactly; reciprocal multiplication is not substituted.
Fine codes can reach magnitude510. Balanced HIGH=floor((q1+128)/256) can be
-2,-1,0,1 or2; LOW=q1-256HIGH fits signed8. This differs from the previous
independently scaled symmetric9 fine quantizer, whose HIGH was only-1/0/1.

An active row takes fine precision only when at most four HIGH entries are
nonzero; otherwise it keeps unchanged affine coarse precision. Fine rows have
zero center. Zero-HIGH refinements are legal and still pay their query work,
although none occurs among the selected rows in this twelve-case campaign.
Normal S/2 is required; the reference rejects inadmissible ranges explicitly
for a coarse fallback. It does not implement that fallback circuit.

No receiving matrix product chooses a mode. Current observation, one source
DIV, two integer queries, zero-point division per row, clipping and buffers
remain paid. The full-array reference retains FP32 normalized values and two
candidate code arrays. A proposed packed carrier costs384B/K256; its actual
INT16 container costs512B. Neither is a measured physical transfer reduction.

## Actual paired receiver results

All three controls use identical vertical-first F2 input transforms, cached
W8 banks, source/weight scale order and late FP32 inversion. Every old-hybrid
source, decision, integer product, source-scaled product and final output
identity reproduces. The ordinary affine output error also exactly reproduces
its historical comparator, now actually rerun.

| Twelve-case pooled quantity | Affine8 | Old two-DIV hybrid | Shared half-step |
|---|---:|---:|---:|
| Squared output error |418,577.297684|356,633.922564|325,273.929888|
| Ideal source squared error |78,433.554358|57,368.769883|51,624.608872|
| Source DIV values |6,291,456|12,582,912|6,291,456|
| LOW array vectors |98,304|98,304|98,304|
| Sparse128-lane correction steps |0|61,828|36,804|
| Sparse weight-row reads, logical bytes |0|7,913,984|4,710,912|
| Affine correction vectors |96,528|72,128|84,192|
| Maximum sparse coefficient magnitude |0|1|2|

The new rule refines3,093 of24,576 source rows, versus6,110 for the old hybrid.
Its9,201 unique HIGH entries include996 magnitude-two coefficients. Preparation
is reused across four output panels; repeated corrections, reads and offsets
in the table include that fanout. Fixed LOW array egress is unchanged. The
row/correction reference does not establish a new packet lifetime or ARG/RESULT
arena; the old decoder's signed-HIGH guard must be explicitly adapted first.

Output error improves in12/12 cases against affine8 and9/12 against the old
hybrid. The three unfavorable old-hybrid comparisons increase squared error
by1.153%,2.889% and1.263%. All remain visible. Fewer refined rows can still
improve aggregate error because accepted rows have a finer grid; neither
source error nor pooled local output error guarantees final neural quality.

With degree4 and W8 magnitude127, an accepted fine row has absolute integer
dot bound ((256-4)128+4*510)127=4,355,592, below2^23. The coarse bound is
255*256*127=8,290,560, also below2^23. Thus permitting magnitude510 does not
by itself require a wider integer/FP32 retirement boundary for this rule.
Integer corrections must still merge before source scaling.

## Verification and next gate

The complete run executes clean public source
`73dd37a5135d60bcd6103aaf0d40d3e2676989c7` under200MiB/no swap/one CPU,
peak RSS125,340KiB, with no Torch/model construction. Independent direct
queries reconstruct all24 groups, source/correction counts and historical
identities;31 executed source Git blobs verify. Four deliberately corrupted
records fail. Fifty-one affected source tests and sixteen focused probe/source
tests pass. The [capsule](statistics/2026-12-07-shared-affine-refinement/README.md)
preserves all results, source and failures, without neural tensors or weights.

The failed first receiver attempt selected the wrong weight axis and stopped
before any complete operator; its original partial report/log are retained.
Two150MiB test launches hit a transitive eager Torch import; a lazy fallback
import removes it and the subsequent bounded tests pass. Neither failure is
silently presented as a completed run.

This combines existing affine quantization, query-preserving rounding and
sparse correction. Its specific practical benefit and distinction from prior
hardware require further work. Next check portability on existing denoiser
projection sources, then complete-network quality and real shared-service
costs. More offsets, coefficient-two handling, observer/holding work and
physical routing may change the favorable local frontier. CPU execution time
is not chip time, and none of these counts is measured target energy.
