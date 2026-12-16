# Paid observations of wide tiles under a causal RMS guard

This study extends the [periodic GEMM, residual and RMSNorm graph](../2026-12-16-gemm-rms-periodic/README.md).
A precision mask selects the tiles executed with narrow arithmetic.
An observation mask includes every narrow tile and can also include
wide tiles. Observing a wide tile can establish a lower bound on
the reference squared norm without increasing the error bound.
The observation server charges the same latency for observing a
wide or a narrow tile. A narrower issue follows its own observation
and all earlier observations on that server.

The numerical guard checks the accumulated upper error bound
against the accumulated lower reference energy, including the
RMS regularizer. The prefix version checks the inequality before
each narrow tile. Its wide fallback leaves the error bound
unchanged. The terminal version checks only the complete group.
It can use late observations to balance an error already incurred
earlier. The timing comparison is for accepted fixed masks on
saved inputs, with the modeled observation latency explicitly
charged.

## Numerical and periodic evidence

| Code width | Causal masks using narrow-tile observations only | Causal masks allowing wide-tile observations | Masks admitted by the terminal test |
| --- | ---: | ---: | ---: |
| 4-bit | 17 | 17 | 19 |
| 8-bit | 90 | 102 | 104 |

These are distinct precision masks per cohort, summed over 16
cohorts with a tolerance of 1 / 64. Each mask can have multiple
valid observation plans. We checked all 81 combinations of
precision and observation across one or two resident result
frames, a shared vector port and two converter slots. The
observation latency controls were 2, 8 and 16 model ticks,
with repeating schedules under two shared-link calendars.

| Code width | Attained prefix wins over narrow-only | Prefix witness beats narrow-only lower bound | Terminal witness beats prefix lower bound |
| --- | ---: | ---: | ---: |
| 4-bit | 0 / 192 | 0 / 192 | 9 / 192 |
| 8-bit | 12 / 192 | 9 / 192 | 0 / 192 |

For 8-bit, all wins come from one positive-filter SANA/8 cohort
tested at multiple service settings. With one result frame and
the `FFFFR` calendar the causal narrow-only policy reaches its
cycle bound at 186 ticks per input group. Observing the first
tile while keeping it wide allows three later tiles to use
narrow arithmetic, reaching the new bound at 178. This result
holds at all three tested observation costs in this setting.
All nine strict wins use a precision mask that is unavailable
under narrow-only observations, and their periods are below the
lower bound over every plan with an already available mask.

For 4-bit, a positive-filter LTX-256/9 cohort has one-frame
witnesses at 202 ticks under the prefix guard and 194 with the
terminal test. The faster candidate narrows the third tile
and uses an observation from the fourth tile. None of the
observation supersets for that precision mask can certify it
at the third tile's issue point under the tested order.
The result quantifies a potential improvement from earlier
access to statistics. The terminal witness itself offers no
causal justification for that action.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49786461435)
checks 10,368 prefix inequalities, 486 timing graphs,
219,516 original edges and 593,620 event offsets in 972
repeating schedules. It confirms the baseline for 32 unchanged
timing rows and verifies that the exact timing lower bound
never decreases with observation latency for a fixed action
pair. The [archive index](index.json) records the source and
evidence hashes. The study does not measure observer circuit
latency, fallback timing on unseen inputs, native RMS roundoff
or hardware energy.
