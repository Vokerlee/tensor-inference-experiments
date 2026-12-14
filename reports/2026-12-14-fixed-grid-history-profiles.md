# Exact cost profiles with an unknown initial controller state

The first hosted gate passed. The compiler preserved complete accumulated-cost
functions over unknown initial fixed-grid states, including hysteresis,
time-varying prices and switching charges. An independent enumerator checked
the functions, full states, group bindings, paired extrema and operation
counters. Eight deliberately corrupted records were rejected.

This verifies a finite implementation contract. It does not establish a new
general formalism, practical simulator acceleration, neural-network quality,
physical energy savings or applicability to arbitrary floating-point control.

## The reference and the information available

The controller rounds `(state + observation) / 2` to the nearest integer,
breaking ties to even. States and observations lie on a fixed grid `0, ..., Q`.
Hysteresis selects low at or below its lower threshold, high at or above its
upper threshold, and retains the old mode between them. The initial mode is
known before the first guard; the initial scalar lies in a supplied integer
interval `[L,U]`.

Every subsequent observation, threshold and price is disclosed and independent
of that unknown initial scalar within the declared family. The policies may
receive different disclosed observation words. Replacing a reference neural
trajectory with observations from a diverged cheap trajectory is outside this
contract. Obtaining the initial enclosure and subsequent observations is an
explicit acquisition obligation, not a free consequence of this compiler.

The score adds a baseline, a mode-dependent increment and a switching charge.
These are synthetic target-work units. Scalar replay, metadata and tail-state
updates belong to a separate host-analysis ledger. Past uncertain cost is not
reset: this implementation starts a new matched segment with zero prior score.

## What the compiler retains

For initial width `W = U-L`, the startup bound is
`d = ceil(log2(max(1,W-1)))`. The construction uses actual integer rounding;
the logarithm is implemented by integer bit length. Prefix mode cuts are
found through causal replay and binary search. Prefix costs remain attached
to their initial-state cells.

After startup, up to three scalar levels and four complete `(state, mode)`
pairs suffice for one policy in the declared model. The implementation then
updates those tail histories while retaining their separate prefix costs.
For two policies, at most sixteen attainable pair groups carry the exact
range of the cost difference. It never forms impossible combinations of
independent marginal states.

The general bounds and proofs remain hand arguments. The finite gate checks
them on the recorded corpus; it does not mechanize a theorem for every grid,
word or horizon. This profile is also different from a minimum observer that
must answer every possible future observation word.

## Complete corpus and countercontrols

| Corpus | Preserved and independently checked |
| --- | --- |
| Single Q7 | All 0–4-step words over `0..7`, both initial modes: 9,362 complete profiles with all eight initial states. |
| Paired Q7 | All 1–4-step pair words from `{0,3,7}²`: 7,380 complete paired profiles. |
| Long Q255 | Four fixed patterns, every prefix 0–64: 260 records, each with all 256 initial states. |
| Wide Q65535 | One 32-step paired word with every one of the 65,536 initial states. |
| Persistent-state control | All 65 prefixes of a 64-step constant-input trace; four distinct complete states are attained and persist. |
| Edge and API controls | 64 interval/mode profiles, zero prices, invalid inputs and atomic paired-input rejection. |
| Floating counterinterface | 66 retained binary32 initial words and 64 halving steps, with all source, state and threshold words. |
| Feedback and prior-cost controls | Actual state-dependent observation streams and explicit preservation of a prior score. |

The attaining example has terminal pairs `(0,0)`, `(1,0)`, `(2,0)`, `(2,1)`.
Small state-image size therefore does not imply complete forgetting or the
absence of hysteretic memory.

The binary32 fixture preserves distinctions under exact halving because its
spacing changes with the exponent. The claim about the full alphabet's 65
connected winner cells remains analytical; only retained sources, cut
neighbors and the endpoint were executed. A parity descriptor is retained as
a stronger control: interval-cell counts are not general storage or work
lower bounds. State-dependent observations likewise invalidate the fixed-word
premise. Neither negative is hidden as an unsupported positive case.

## Wide-case outcome and the strong direct control

For the wide paired word, the recorded exact contrast is `[36,48]`, so the
declared score favors policy B for every admitted initial scalar. This is a
finite synthetic-program certificate, not an energy ranking of trained models.
The recorded compiler work is:

| Policy | Startup | Prefix replay updates | Tail updates | Total observation-word reads |
| --- | ---: | ---: | ---: | ---: |
| A | 16 | 2,643 | 32 | 2,675 |
| B | 16 | 2,804 | 48 | 2,852 |

The paired query used four attainable pair groups. Complete initial-state
enumeration for one policy would execute `65536 * 32 = 2,097,152` scalar
updates. But a direct execution with the true initial state already known
requires only 32. Therefore the profile counts establish a reduction of
uncertainty-enumeration work, not an unconditional advantage over reference
simulation. Initial-state acquisition, generic relational filters, lazy
reconstruction and source-specific exact methods are mandatory competitors.

By the final wide step, the recorded tail states and tail charges have
coalesced within each policy. Separate prefix costs still matter and were
checked. Keeping only the final state would lose the accumulated comparison.

## Independent audit and provenance

The auditor imports no producer or compiler. It uses a separate integer-half
rounding rule and direct initial-state trajectories. It reconstructs monotone
predicate search lengths from complete enumerated predicates, checks exact
prefix costs and terminal bindings, and verifies attainable paired extrema.
The floating oracle checks exponent/word identities without producer floats.

Rejected corruptions alter the initial range, a cut, a mode, prefix cost,
terminal grouping, tail cost, pair attainability or the floating-grid scope.
All partial rows are flushed and failures retained before propagation.

- [First run 49374090697](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49374090697),
  job `151954534199`, attempt 1, success.
- Source `bfc42903eb37f3c3d2d635e21efcc3b1127c0b61`, tag
  `research/fixed-grid-history-profiles-source-20261214`.
- [Complete evidence ZIP](statistics/2026-12-14-fixed-grid-history-profiles/evidence.zip):
  13 members, 270,718 bytes; SHA256
  `f09cf60824f58904c4d6435656c63917257f15543ac4fd94126d614f73210a1a`.
- [Full hosted log](statistics/2026-12-14-fixed-grid-history-profiles/hosted.log)
  and [source/member bindings](statistics/2026-12-14-fixed-grid-history-profiles/manifest.json).
- [Compiler](../scripts/fixed_grid_cost_profiles.py),
  [producer](../scripts/probe_fixed_grid_cost_profiles.py),
  [independent auditor](../scripts/audit_fixed_grid_cost_profiles.py).

Protocol SHA256:
`4c89d52ac87ce7b73c17d51f8804faf97f0688821084f37c7585118a95701dc9`.
Full source-freeze SHA256:
`8f5fdf95d80295edddf0caac545cd65d7c1225c4e14ea116f13f3c7b2241aef6`.
All four transitive source/workflow bindings were frozen before the first CI
push. No numerical rerun, local numerical execution, model, package, cache,
artifact service or paid runner was used. Earlier sources and evidence remain
unchanged.

Python 3.12.16/Ubuntu 24.04 verification resources: producer/auditor user CPU
2.84/1.97 seconds, wall 2.92/2.01 seconds, maximum RSS 46,480/67,380 KiB.
The processes perform different tasks, so these numbers are neither a
compiler-versus-reference benchmark nor modeled-device timing.

## Next scientific boundary

The useful new test is how disclosed observations and newly unresolved ones
compose, with the full price of their acquisition. The present gate must not
be expanded into another grid sweep or used to select a PhD topic by itself.
General scan, symbolic state analysis and relational cost methods remain
established baselines; a broader contribution needs a useful construction or
limitation beyond this verified specialization.
