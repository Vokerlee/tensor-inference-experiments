# Exact tie-mask ordered accumulation: correct, but slower than native controls

## Decision

The [paid-layout follow-up](2026-12-09-prefix-tie-layout-cost.md) qualifies the
comparison below: all frozen-data cases still lose after charging transposition,
while one favorable synthetic case has a small observed advantage. The original
table compares prepared layouts and is preserved as such.

Park this acceleration path. Replacing the six-integer transfer tree with a
single base-prefix scan and warp tie masks preserves exact ordered results,
but it loses to the strongest native exact control in every measured case,
including a deliberately favorable cohort. More model or threshold sweeps are
not justified by this result. The mathematical identity remains reusable.

## Precise question and contract

Can ordered nearest-even additions be reconstructed more cheaply on certified
fixed-spacing segments? The reference starts at zero and performs 256 separate
binary32 additions in the specified input order. Inputs are already formed
binary32 product tapes. This is not a once-rounded exact-real sum, an arbitrary
GPU MMA model, or a full matrix multiplication benchmark.

[Kapre and DeHon](https://doi.org/10.1109/ARITH.2007.25) already target exact
ordered accumulation through speculative parallel prefixes and correction.
Generic prefix scans, arithmetic emulation and rounding guards are established.
This experiment tests a particular reduced-state implementation and its full
cost against native exact controls; it does not claim invention of those ideas.

## Prefix identity and certificate

Let the supplied positive normal initial state be y0=n0*u in a binade whose
spacing is u. For term j, let a_j=floor(t_j/u) and r_j=t_j/u-a_j. Define
g_j=a_j+1 when r_j>1/2, and g_j=a_j otherwise. Let B_j=sum(g_i,i<=j).
At a tie r_j=1/2, g_j is the floor and the rounding correction is zero or one.
That correction makes the accumulator code even.

Let q_1<...<q_h be the tie positions. Put p_0=n0 mod2 and
p_l=B_(q_l) mod2 for l>=1. Every hypothetical fixed-grid prefix is

```text
n_j = n0 + B_j + sum(p_(l-1) XOR p_l, over q_l <= j).
```

After any tie the parity is zero; between consecutive ties only the base
increments change parity. This proves the correction formula, including
negative terms when their floor is used. A warp scan computes B; ballots mark
ties and their parity, and prefix population counts supply the corrections.

For p significant bits including the leading bit, accept only when every new
prefix satisfies 2^(p-1)<n_j<2^p. The fixed-grid rounding cells then agree with
the floating format at every step, proving equality by induction. Sign reversal
handles negative sign-stable initial states. Zero/nonfinite states, unsafe leaf
decoding and spacing transitions use the original ordered fallback.
For 32 terms, bounding both possible leaf increments below 2^23 in magnitude
keeps every signed integer scratch value below 2^29 in magnitude.

## Correctness evidence

The rational experiment covers every four-term tuple from quarter-unit values
-1,-3/4,...,1 and all eight initial p4 codes. All 52,488 fixed-grid prefix
trajectories match direct nearest-even recurrence. The floating-binade guard
accepts 36,087; all their actual-format prefixes match. Naively rounding terms
independently gives a wrong final result in 11,610 accepted cases.

The native experiment reuses 144 frozen BF16-converted P/V product trajectories
of length256. A second cohort has one large initial term followed by small
tie-rich terms, supplying a favorable regime. Larger batches repeat the same
144 trajectories. All 105,120 native output words and 21,024 admission-mask words
pass producer-independent replay, including every fallback.

Of 1152 original 32-term chunks, 409 are accepted: 320 are nonidentity, 253 contain
ties, and 144 would get a wrong final result from independent term rounding.
The favorable cohort accepts 1008/1152 chunks after its initial warmup; all 1008
are nonidentity and contain ties. Thus the favorable case tests useful work,
rather than only identity or exact-grid shortcuts.

## Paid GPU cost

All five methods have the same ordered-value reference: native thread-per-output
in both row-major and column-major layouts, a cooperatively loaded warp-serial
control, the earlier packed transfer tree, and the new prefix mask method.
CUDA events measure seven rotated rounds with repeated graphs on RTX 4070.
Every method's outputs are checked before and after timing.

| Cohort | Trajectories | New method, microseconds | Time / best exact control |
| --- | ---: | ---: | ---: |
| Frozen P/V | 144 | 3.9318 | 2.031 |
| Frozen P/V | 1152 | 7.7088 | 1.767 |
| Frozen P/V | 9216 | 35.6416 | 5.145 |
| Constructed ties | 144 | 3.2636 | 1.384 |
| Constructed ties | 1152 | 5.5162 | 1.400 |
| Constructed ties | 9216 | 27.3684 | 3.971 |

The candidate pays leaf decoding, scan, ballots, range checks and sequential
fallback. Product generation, host/device layout preparation, graph setup and
host transfers are excluded equally; a complete application would pay them.
The desktop GPU is not isolated, so small differences would be inconclusive.
The observed losses are substantial, and even high admission does not rescue
this implementation. Extra parallelism within K competes with the parallelism
already available across outputs.

## Scope and retained value

The implementation establishes the exact prefix identity and a working CUDA
realization, but does not establish a useful acceleration. It measures host
simulation arithmetic, not NPU cycles or energy. A different contract or
architecture needs its own justification; another parameter sweep is not that.
[Complete evidence and independent audit](statistics/2026-12-09-prefix-tie-mask/README.md)
retain every case, raw timing, output, mask, source and resource record.
