# Scale-state control with an output-restoration alternative

The first hosted gate passed. Nearest-scale projection and a median-phase
controller have different costs on the same admissible requests when the
transition metric changes. More importantly, retaining one prepared RHS and
restoring output scales preserves every directed reference in this family.
Consequently, a hard feasible-scale set is not the full physical action set.

These are finite software-model results. Chasing, metrical task systems,
phase halving and constant-request rent/buy are established methods; this
gate does not introduce a new general online apparatus or demonstrate energy
savings, neural quality, or custom-accelerator conformance.

## Numerical and state contracts

The scale menu is `0, ..., 14`. Request `[j, k]` generates BF16 activations
from the powers `2^(j+8)` and `2^(k-6)` using one fixed coordinate pattern.
Both powers are exactly normal E4M3FN after input scaling by `2^-a` precisely
when `j <= a <= k`. Every nonempty interval in the menu is represented.

The original coefficient matrix has 256 rows and 128 columns, with entries
`(-1)^popcount(i & n) * 2^-6`. Prepared RHS state `r` stores this matrix
multiplied by `2^r`. All 15 banks are normal E4. Their complete dense payload
is 480 KiB, before staging, descriptors and current operands. This inventory
is a cost to account for, not a requirement to keep every bank resident.

One E4 frame has K256/N128; the BF16 reference executes two K128/N128 partials
and explicitly merges their FP32 outputs. Products and additions use FP32
nearest-even rounding; E4 operands use FTZ. Original inputs, both reference
tiles, all prepared banks and complete 128-word result vectors are retained.

The emitted input scale `a` and resident RHS state `r` are distinct. A native
return is the original result multiplied by `2^(r-a)`; output scaling by
`2^(a-r)` restores the same reference exactly in these directed cases.
Exactness of this particular arithmetic family is not general invariance of
floating-point matrix multiplication under arbitrary scale changes.

## Complete policy corpus

The hard corpus contains every sequence of 1–4 nonempty intervals over four
states: 11,110 profiles. Each retains projection and median states, phase
intersections, both metric costs and offline paths. Independent full legal
path enumeration verified projection's line optimum and the finite bound
`median_flat <= 3 * (offline_flat + 1)`.

The soft corpus contains all 1–3-request sequences over three states and
four `(move, restore)` prices: `(0,1)`, `(1,0)`, `(1,1)`, `(8,1)`. For all
1,032 profiles, independent full state-path enumeration agreed with the
O(q) recurrence. This recurrence is a hindsight oracle, not the online
selector. A further 64 constant-interval profiles cover horizons 1–16,
threshold decisions and zero-price controls.

Movement and restoration prices are abstract nonnegative units. Line
distance, flat setup and output restoration are separate models; none is a
measured device byte, cycle or energy price.

## Directed outcomes and unfavorable controls

| Case | Complete directed outcome |
| --- | --- |
| D1: requests `[t,14]`, t=1–14 | Flat setup counts: projection 14, median phases 4, hindsight 1. Line projection and line hindsight each cost 14. Fixed RHS performs 14 restorations. |
| D2: request `[1,14]` | Projection moves distance 1; median moves distance 7. Both make one flat switch. |
| D3: constant `[4,10]`, move 8, restore 1 | Threshold rents seven times, then installs once: cost 15. It loses to fixed RHS cost 12 at horizon 12, and beats fixed RHS cost 32 at horizon 32. Hindsight costs 8 in both cases. |
| D4: changing nested requests, move=restore=1 | Closest legal one-request purchases cost 14; global soft hindsight costs 1. A local episode guarantee does not establish a global factor-two guarantee. |
| D5: source powers `2^23` and `2^8` | No normal E4 candidate; complete BF16 reference retained. This request is outside the nonempty-interval policy theorem. |

The threshold API has no horizon input and rejects changing requests. The
hard median API sees only the current interval. Positive results therefore
do not depend on giving these online APIs future observations. D4 is a
deliberate negative about composition when prepared entry/exit states differ.

Restoration cost zero and movement cost zero are retained controls. They can
remove a supposed benefit from expensive switching decisions. Setup-only
ratios must not be reported as total-system savings. Observer scans, source
conversion, bank generation/storage, source buffering and changed overlap
remain unpaid by this synthetic model and must be priced in an application.

## Independent verification and provenance

The auditor imports no producer or controller. Normal codebook membership is
decoded independently for all 120 intervals and 15 scales: 1,800 checks.
Native arithmetic uses exact dyadic grids, integer ties-to-even rounding and
normal-range checks. Every source/reference/candidate binding is checked,
including the explicit BF16 merge and bit-identical restored result.

The capsule contains 54 complete candidate frames (6,912 result words) and
16 complete original sources (4,096 BF16 partial result words). Repeated
frames have explicit content-hash references. Eight corruptions are rejected:
phase intersection, transition metric, resident state, restoration exponent,
RHS byte, restored word, missing reference, and a false global composition
claim. Passing finite checks does not mechanize the accompanying general
mathematical arguments.

- [First run 49362546737](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49362546737),
  job `151913333539`, attempt 1, success.
- Source `c14edce8db1598fb921bfb09584af20ce2f8b388`, retained tag
  `research/scale-transition-control-source-20261214`.
- [Complete evidence ZIP](statistics/2026-12-14-scale-transition-control/evidence.zip):
  132 members, 214,221 bytes; SHA256
  `0dac9ff8871f084b87b65a43620bc656a434087c6659214bfed1e6a9ec6c4c64`.
- [Full hosted log](statistics/2026-12-14-scale-transition-control/hosted.log)
  and [member/source bindings](statistics/2026-12-14-scale-transition-control/manifest.json).
- [Controller](../scripts/scale_transition_control.py),
  [producer](../scripts/probe_scale_transition_control.py),
  [independent auditor](../scripts/audit_scale_transition_control.py).

Protocol SHA256:
`1839260577c4d46ace45e2b373aaa00716c66db7f04d3d568bf2e1273b047712`.
Full transitive source-freeze SHA256:
`61f3ae85ba63dd7d209f8630e35c91aeebc19ce92ac4b385e197293e462499dd`.
All ten source/workflow bindings were frozen before the first CI push.
There was one numerical run, with no numerical rerun or local numerical
execution. A local log-extraction delimiter assumption failed and was fixed
using the already downloaded log; this did not execute or change the model.

Python 3.12.16/Ubuntu 24.04, stdlib only. Producer/auditor user CPU was
2.19/10.43 seconds, wall time 2.27/10.48 seconds and maximum RSS
25,620/55,228 KiB. These are verification resources, not modeled-device
performance. No package/model downloads, cache, artifact service or paid
runner were used. Earlier sources and evidence remain byte-identical.

## Scientific consequence and next boundary

A feasible numerical representation, an available persistent encoding and a
priced physical action are three different objects. Omitting the restoration
route would turn a restricted action menu into an unsupported switching
requirement. This gate establishes that distinction on complete native
words, rather than only on an abstract interval example.

The next question is whether a useful region survives legal fixed-RHS
restoration, source conversion, state retention and real interface costs in
less restricted arithmetic. It also requires a matched reference trajectory:
an oracle on one policy's realized tensor stream does not automatically
compare another policy's changed neural trajectory. Neither that broader
fidelity question nor a physical price model is resolved by this gate.
