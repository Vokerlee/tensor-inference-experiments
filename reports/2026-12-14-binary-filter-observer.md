# Exact observation of a source-restricted native filter

The integer observer agrees with every native transition in seven complete
finite domains. Independent graph minimization also gives the predicted minimum
observation classes. This validates a restricted mode-preserving implementation;
it is not a simulator speedup, device-energy result or neural-quality experiment.

## Reproducible reference contract

The filter computes `RN(RN(s/2) + RN(y/2))` with nearest-even binary arithmetic
and gradual underflow. Its exact source alphabet is `{0, 1}`. A hysteretic mode
resets low at `s <= 2^-h`, high at `s >= 1/2`, and otherwise retains its value.
Only the current and future modes are observed. The numerical filter value,
exception flags and arbitrary other sources are outside this contract.

Initial states cover every native value in `[0, 1]` satisfying the post-guard
invariant: low mode requires `s < 1/2`, high requires `s > 2^-h`. The separate
zero-start result restricts the graph to states actually reachable from zero.
Significand precision is `p`; the critical midpoint and its half are normal.
The custom formats below are diagnostic filter formats, not multiplier modes.

The candidate initializes from exponent/fraction bits and then uses an integer
magnitude counter and mode. Initialization still requires the supplied reference
state; this experiment does not obtain an unseen reference flag for free.

## Complete finite-domain results

| Format | p | h | Bias | Proper native states | Transitions | Minimum classes | Zero-start minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom | 3 | 3 | 6 | 32 | 64 | 6 | 4 |
| Custom | 4 | 3 | 7 | 72 | 144 | 7 | 5 |
| Custom | 5 | 3 | 8 | 160 | 320 | 8 | 6 |
| Custom | 8 | 3 | 11 | 1,664 | 3,328 | 11 | 9 |
| Custom | 4 | 2 | 7 | 64 | 128 | 6 | 5 |
| Custom | 8 | 7 | 11 | 2,176 | 4,352 | 15 | 9 |
| BF16 | 8 | 3 | 127 | 16,512 | 33,024 | 11 | 9 |

All 20,680 proper native states and 41,360 binary-input transitions are retained.
The independent auditor checks coverage, rounding, readouts, candidate successor
classes and bijection with the coarsest stable output partition. Merely matching
class counts would be weaker. The observed minima equal `p + h` for arbitrary
proper initial states and `p + 1` from zero in these seven contracts.

Nine or eleven BF16 observation states require four logical bits. This is an
information result: the Python dataclass is not a packed four-bit object. A
packed implementation, lookup tables, state access and actual execution costs
remain separate. Direct native scalar filtering is the strong baseline.

## FP32 witnesses and alphabet boundaries

FP32 was not exhaustively enumerated. The evidence contains 27 proper initial
representatives, all 351 pairwise distinguishing suffixes, and 5,856 independently
replayed native updates, with the corresponding exact-real traces. These are
finite lower witnesses and selected transition checks. The universal FP32 upper
argument and the real-valued companion remain analytical, not exhaustive tests.

For both BF16 and FP32, two same-length binary prefixes reach the same observer
state. Adding the ordinary source value `1/4`, followed by zero, gives different
true modes. The implementation refuses `1/4`. Its exact binary-source contract
must not be silently extended to arbitrary activation statistics.

All seven edges of a canonical rich-source generator are replayed. A rich-source
sequence realizes mode word `110110`, whereas every one of the 64 binary source
words of length six fails to realize it in FP32. Choosing a source to realize
an output word differs from preserving the output on the same supplied source.
These finite controls do not establish complete rich-input equivalence by sampling.

The auditor rejects seven faults: a floor-exponent class, strict midpoint
absorption, discarded initial mode, strict lower threshold, false success after
alphabet expansion, a real-valued observer substituted for native history, and
a corrupted native transition word. Each rejected mutation and its witness are
retained in the complete audit record.

## Independent execution and retained evidence

Frozen source: `c96e8dd615d069c816bb73900f7abf1cf1ea7400`, retained tag
`research/binary-filter-observer-source-20261214`.
The [first hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49269744844)
succeeded on attempt one, job `151584633571`. Eight boundary/refusal contracts
passed before the producer and auditor. CPython 3.12.16 and the standard library
were used on a standard Linux CPU, with no models, GPU, extra packages, caches
or uploaded artifacts. No numerical code ran locally.

The producer uses exact fractions and ordered-word midpoint search. The auditor
imports neither candidate nor producer and independently uses integer mantissas,
exponents, rounding and graph partition refinement. The frozen protocol SHA256 is
`4f5140757da91eeeaa2876fddd78a1cfb070f2cff9899664d12b60d439b757b8`.

Complete evidence is in [the five-member capsule](statistics/2026-12-14-binary-filter-observer/evidence.zip),
[the manifest](statistics/2026-12-14-binary-filter-observer/manifest.json), and
[the full hosted log](statistics/2026-12-14-binary-filter-observer/hosted.log.gz).
The capsule contains full native graphs, FP32 paths, alphabet controls, source
bindings and oracle partitions. Its 154,041 compressed bytes preserve 1,154,193
raw bytes; it is not a digest-only substitute.

The test, producer and auditor wall times were 0.16, 1.59 and 1.09 seconds;
peak RSS was 44,676 KiB. These are verification-process resources, unrelated
to target-device time or energy. Binary activity/outlier flags are a possible
application, not a measured network workload here. Controller work can be a
small fraction of system energy, so these results alone do not justify an
end-to-end energy optimization.

Future-suffix equivalence and minimum-state reasoning are established automata
foundations. The restricted native formulas and their practical value require
separate priority and application assessment; this experiment does not invent
that general apparatus. See [Rabin and Scott's original paper](https://www.cs.cmu.edu/~cdm/resources/RabinScott1959.pdf),
Chapter I, Section 2, Theorem 2 and Corollary 2.1.
