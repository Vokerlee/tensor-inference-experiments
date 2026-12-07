# Consecutive LTX tokens change the correction-reuse result

Replacing four widely spaced sampled tokens with complete consecutive rows
changes the measured opportunity substantially. In twelve selected projection
inputs, exact live-state reuse removes 5.23% of LOW+HIGH array vectors against
the stronger affine9 frequent-symbol-compensated baseline. This is a useful
execution opportunity, not measured energy savings or an established novel
algorithm. The [full evidence](statistics/2026-12-07-contiguous-high-state/README.md)
retains all contexts, histograms, controls and independent checks.

## Native data and controls

Use the existing pinned LTX-Video checkpoint and original short native clip:
9 frames, 256×256, 50 denoising steps. Capture steps 0 and 49 and blocks 0, 23
and 47. Each attention-output operand is `[2, 128, 4096]`; each FFN-output
operand is `[2, 128, 16384]`. The leading dimension contains the separate
classifier-free-guidance batches. These twelve inputs contain 31,457,280
activation values, represented in the capture as exact BF16 bits.

All 48 earlier sampled source rows match bit for bit. Native pipeline and
transformer source files, prompt archives, used checkpoint shards and the
saved preceding-step latent are checked against the original capture. No
decoder, text encoder, downloaded model or full 50-step rerun is needed.
Only one native transformer block is resident at a time; the final requested
FFN projection is stopped at its input hook. Earlier projections execute
normally so that later blocks receive native values.

The [previous controls](2026-12-07-live-high-state.md) remain unchanged:
raw/direct, raw/live, compensated/direct and compensated/live, all with the
same uniform affine9 codes, scale and zero point. LOW is the unsigned low
eight bits; HIGH is bit eight. State resets at every K256 group, CFG batch and
M16/M32/M64/M128 tile. A separate four-sample control also respects CFG
boundaries; it is therefore not identical to older four-row cross-batch
aggregation. No state is carried across weights, layers or denoising steps.

## M128 results against the stronger direct control

An array vector means one input to one active padded N128 weight bank. These
are neither complete-network counts nor target clocks. Sparse additions,
observer work and retained-state costs accompany them.

| Step | Block | Projection | Direct array vectors | Live array vectors | Reduction |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 0 | Attention output | 8,188 | 7,604 | 7.13% |
| 49 | 0 | Attention output | 7,536 | 5,146 | 31.71% |
| 0 | 23 | Attention output | 8,192 | 8,186 | 0.07% |
| 49 | 23 | Attention output | 8,192 | 8,077 | 1.40% |
| 0 | 47 | Attention output | 8,192 | 7,721 | 5.75% |
| 49 | 47 | Attention output | 8,192 | 8,172 | 0.24% |
| 0 | 0 | FFN output | 16,977 | 16,784 | 1.14% |
| 49 | 0 | FFN output | 18,267 | 17,346 | 5.04% |
| 0 | 23 | FFN output | 23,680 | 22,456 | 5.17% |
| 49 | 23 | FFN output | 26,893 | 25,895 | 3.71% |
| 0 | 47 | FFN output | 19,517 | 18,163 | 6.94% |
| 49 | 47 | FFN output | 28,418 | 27,161 | 4.42% |
| | | **Selected-input total** | **182,244** | **172,711** | **5.23%** |

The best attention case is strongly dependent on block and step. It cannot
justify a network-wide 31.71% claim. Larger M tiles help only modestly in that
case: M16 removes 30.41%, compared with 31.71% for M128. The complete M sweep
is retained rather than selecting only the strongest configuration.

## Costs that decide whether the opportunity is useful

Across these M128 contexts, HIGH array vectors fall from 59,364 to 49,831.
Sparse weight-row update steps fall from 136,992 to 89,235. There are 51,809
delta rows, including 30,005 exact repeats. Offset correction remains required
for all 122,880 rows; LOW work also remains unchanged.

The live observer adds 31,180,288 source XOR bit comparisons and 4,055,040
source-history write bytes. The proposed correction-packet inventory falls
from 2,223,036 to 1,901,560 bytes. This inventory is not a serialized hardware
wire format, and the added local history traffic is larger than its reduction.
The physical locations of these accesses matter.

A proposed state reserves 512 bytes for 128 FP32 outputs plus at most 33 bytes
of source history per active weight context. A register-resident, fused path
and a spilled SRAM path have different costs. Neither register accesses nor
the latency of waiting for a seed are free. The longest observed delta chain
is 127 rows. Extra buffering, dependency service, shared ports and simultaneous
contexts can consume the benefit.

Let `eH` be the energy of one baseline HIGH array event and `eS` that of one
sparse weight-row update. For the selected aggregate, the gross execution
budget available to pay additional costs is
`9533*eH + 47757*eS`. Observer, state, control, buffering and altered scheduling
must fit within that budget. HIGH operands are binary: their baseline switching
and gating may already be cheaper than an ordinary U8 operand. Assigning every
saved HIGH event the cost of a full U8×I8 event would overstate the benefit.

## Validation and contribution boundary

An independent audit checks all codes/containing steps/centers in bounded
chunks, rebuilds route counts without importing the scheduler, and checks
every context's coverage, HIGH-distance histogram and aggregate. Synthetic
signed-W8 tests verify exact correction products and INT16 bounds. The source
screen does not load actual receiving weights or measure a full quantized
generator. Preserving affine9 arithmetic does not establish that affine9 has
acceptable end-to-end generation quality.

[ISTS](https://arxiv.org/html/2611.34630v1) already develops bit-slice partial-sum
reuse with sparse flips, including hardware online matching. Its reference
organization differs from the one-state stream tested here; this does not
make the recurrence novel. [Panacea](https://arxiv.org/abs/2412.10059v1) already
exploits frequent nonzero slices with compensation. Reuse across diffusion
steps, such as [Phantom](https://arxiv.org/html/2611.06019v1), is another important
baseline, with a different retention domain. Exact execution, observation cost,
storage domain and quality control must be compared separately.

The immediate research gate is a feasible fused schedule and a paid observer/
state ledger against these stronger alternatives. The new contiguous operands
also support other representation and precision experiments without another
model load. This result preserves a candidate and corrects a sampling bias;
it does not settle the PhD topic.
