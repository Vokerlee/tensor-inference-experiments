# Exact query certificates do not imply useful fine-bit read gating

## Question and frozen boundary

Can a later INT8 query avoid enough reads of a previously stored BF16-derived
window to justify a per-lane endpoint certificate? This experiment tests one
fixed layout, high eight bits plus three fine bitplanes. It is not a search
over codecs or a claim about all conditional-memory schemes.

Inputs are the same two public captures of 24 SANA decoder convolution
operators: 10,063,872 BF16-valued source elements, 159,232 valid-window K groups
and 40,255,488 scalar queries. Each 6×6 patch supplies sixteen 3×3 windows.
Whole-pixel source atoms have `gcd(C,256)` lanes; queries use complete atoms.
No weights, new captures, receiving products or neural execution are needed.

## Certificate and paid controls

The established eleven-bit representation retains a signed magnitude-word
offset `d` around each source cell's BF16 maximum. Its decoder is monotone in
`d`. A signed high byte `h=d>>3` bounds that code between `8h` and `8h+7`, clipped
to the source's valid code range. With a frozen monotone INT8 converter, equal
endpoint codes certify every possible retained value. Unequal endpoint codes
request all three fine bits. The converter is explicit FP32 division,
ties-to-even rounding and symmetric clamping; no reciprocal is substituted.

The controller needs two endpoint conversions per value and a final conversion
for unresolved values, plus byte-mask construction, decode, buffering and
control. The mask is built before fine reads. No receiving matrix product is
used. These conversion counts are a cost description, not a hardware timing
measurement. The offline probe also computes full references for verification.

The historical POT9 control receives the same optimization effort. Only a source
integer that becomes an exact halfway case on the coarser power-of-two grid
needs its continuation bit. An integer shift/remainder test selects those bits.
POT uses a different final scale policy from the arbitrary-scale query; their
source error comparison is in the [preceding control](2026-12-09-exact-local-scales.md),
and establishes no task-quality ranking.

## Results

Both selected-read reconstructions match all 40,255,488 direct scalar queries
under their respective scale policies. Nevertheless, 21,431,858 values require
fine bits in the eleven-bit layout. Unresolved values are spread across words:
few complete fine-plane transfers can be omitted. The proposed endpoint
controller consequently needs about 2.53 times the baseline's one conversion
per scalar, before the other control costs.

Cold reads below sum exact distinct transfer-line identities within each query.
Separate allocations are independently transfer-aligned; there is no reuse
between queries. All numbers are bytes, not measured energy.

| Transfer unit | Raw BF16, no cached maximum | Packed eleven bits + maxima | Selected split eleven bits + maxima | Selected POT9 + maxima |
| --- | ---: | ---: | ---: | ---: |
| 16 B | 80,510,976 | 57,979,904 | 57,676,896 | 42,898,560 |
| 32 B | 80,510,976 | 60,855,296 | 60,548,224 | 45,478,112 |
| 64 B | 80,510,976 | 71,177,216 | 70,807,936 | 50,698,816 |
| 256 B | 80,904,192 | 132,992,512 | 134,266,880 | 84,260,864 |

At 16–64 B, fine gating saves only about 0.5% relative to ordinary packed
eleven-bit storage. At 256 B, the extra allocation/alignment cost reverses that
incremental saving. Even optimistic unique requested-line unions across all
windows and K groups within each patch save only about 1% at 2–64 B. They assume
perfect retention and do not provide a cache implementation or image schedule.

Only 47,149 POT scalar queries observe a continuation bit. At 32 B, selecting just
those side-bit lines reduces POT traffic from 50,775,040 to 45,478,112 bytes.
Its selection rule is cheaper than two floating endpoint conversions. This is
an optimized existing comparator, not a new codec contribution.

Source writes and capacity remain unchanged by conditional reads: eleven-bit
layouts occupy 13,925,376 logical bytes including maxima; POT9 occupies
11,409,408 bytes. The earlier eight-bit representation occupies 10,151,424
bytes, but cannot generally reproduce independently chosen later query codes.
None of these logical totals is an actual SRAM allocation or energy result.

## Scope and decision

12,800 sampled groups combine multiple source pixels; the rest have no need
for a delayed spatial maximum in this particular current-max query policy.
Separating the mixed groups does not rescue the read gate: at 32 B, selected
eleven-bit reads are 5,233,600 versus 5,260,288 bytes for packed storage. Thus
the weak aggregate is not just dilution by groups that already share scales.

The tested high8/low3 endpoint gate is not justified for implementation by this
evidence. Retain the negative result and the stronger POT control. This closes
neither other layouts nor approximate, task-constrained activation policies;
they require their own concrete mechanism and advantage rather than another
sweep of this design.

Source ownership also matters. In the public
[DC-AE implementation](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/autoencoder_dc.py), a residual
block's first convolution input feeds a raw shortcut; its second convolution
consumes a locally exclusive post-activation tensor. An interpolation block's
convolution consumes an expanded interpolation result, while its shortcut uses
the original input. Virtual nearest interpolation can avoid materializing four
copies, so expanded-tensor sizes must not be charged as compulsory storage.
These graph facts do not themselves give a complete memory schedule.

## Reproduction

The [complete evidence capsule](statistics/2026-12-09-query-bitplane-reads/README.md)
contains every query mask, source ID, transfer count, patch union and control.
The NumPy-only independent audit reconstructs all query results and checks all
9,190 retained arrays without importing the producer or Torch. Public-source
replay also matches the first private execution array-for-array. No models or
weights were downloaded; resource limits remained active throughout.
