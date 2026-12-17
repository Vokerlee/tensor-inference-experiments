# One total energy observation for streaming GRN

The [prefix retention study](../2026-12-17-grn-prefix-retention-gate)
compares admission from a loaded prefix with admission from the complete
original channel statistics. Here the producer discloses one scalar
summary of the original activation map, from which the receiver obtains
a lower and an upper bound on its total energy. We test how many INT8
commitments that summary can certify before the full original per-channel
GRN gains are known. The candidate uses those original gains at execution
time, as does the wide reference. This isolates format selection from
error due to recomputing the gain on encoded values.

## Shared gain domain

Let `C` be the channel count, `p[i]` the original prefix norm, `g[i]`
the complete original channel norm, and `E+` the upper total energy.
The remaining energy is at most `R+ = E+ - sum(p[i]^2)`, so the maximum
possible individual norm is `u[i] = sqrt(p[i]^2 + R+)`. The largest
possible sum of norms is attained by filling each channel up to a shared
norm floor when that floor exceeds its observed prefix norm. For each
pair of unfixed channels, equalizing their norms increases the sum of
roots at fixed total energy. Sorting the prefix lower bounds identifies
which are active and leaves one common radical for the unfixed norms.

Let `nu+` bound the normalizer `nu = eps + sum(g[i])/C`. Then the
normalized values `n[i] = g[i]/nu` satisfy

```text
p[i] / nu+ <= n[i] <= C u[i] / (C eps + u[i] + sum(p[j], j != i))
sum(n[i]) <= C (1 - eps/nu+)
```

Bound the scaled squared-error gap over this box and shared mass. For
each channel, subtract its reference prefix energy from its error at
the proposed format using the same gain `1 + gamma[i] n[i]`. A
nonnegative mass multiplier reduces the bound to one quadratic maximum
per channel inside the allowed interval. One variant also adds a lower
bound for the reference tail. It obtains a norm interval for the scaled
tail and measures its distance from the norm of the constant affine
offset over all unread rows. This latter bound vanishes whenever the
two norm ranges permit cancellation.

The prefix-only test uses the same archived joint certificate as the
parent study. A candidate may pass either the prefix certificate or the
certificate under its supplied energy bounds. After admitting a chunk,
the predicate still guarantees the required error if every unread chunk
stays wide. Retaining the current chunk wide preserves that invariant.

## Supplied summaries

The exact scalar is the total squared norm of the BF16-rounded source.
The two coarse variants accumulate the square of a lower magnitude
obtained by retaining either one or three leading significand bits.
With `b` retained leading bits, the resulting scalar `L` brackets the
total in `[L, (1+2^(1-b))^2 L]`. The exponent-only variant uses only
powers of two. The three-bit variant can use a small square lookup and
shifts. Both bounds derive from the same scalar. On these three maps
the exponent-only upper bound is 2.142–2.223 times the exact energy;
the three-bit upper bound is 1.318–1.323 times the exact energy.

The disclosed summary comes from the full captured source before
the replay begins. An implementation needs it before committing raw
chunks, and must account for source production order, accumulation width
and publication cost. The exact energies occupy 78–80 bits on the
captured sources' common dyadic-square grid. A bounded rounded interval
can replace their exact encoding. The replay does not claim that
the hardware can obtain the summary before a first source pass.

## Results

Three complete 56 × 56 × 384 ConvNeXt V2 GRN sources from one image are
split into 98 chunks of 32 rows each. Each candidate uses the same INT8
covering quantizer and staging model as the parent study. Counts below
are committed INT8 chunks in block order. The exact-column choices
are identical with and without the additional tail anchor, which was
zero on every tested prefix for all three summaries.

| Relative GRN error budget | Prefix only | One exact energy | Exponent only | Three leading bits |
| --- | --- | --- | --- | --- |
| 1/16 | 13 / 11 / 7 | 31 / 32 / 55 | 16 / 16 / 18 | 20 / 18 / 40 |
| 1/32 | 3 / 3 / 2 | 12 / 12 / 27 | 4 / 4 / 5 | 6 / 5 / 11 |
| 1/64 | 0 / 0 / 0 | 5 / 5 / 12 | 1 / 1 / 2 | 2 / 2 / 3 |

At 1/16 with ordinary BF16 fallback, the exact scalar fits all three
maps in 2 MiB including one raw chunk and one trial. The three-bit
summary fits block two only. At 1/32 none of the tested scalar variants
fits with ordinary BF16 fallback. The closest case is block two with
exact energy at 2,108,160 bytes. Supplying the complete original per-channel
energy and sum with the same frozen-gain target had admitted 98 / 98 / 74
chunks at that tolerance in the parent replay. Increasing the expressiveness
of the summary therefore still leaves substantial room in this fixture.

Lossless exponent32 fallback already fits all three maps in the
parent ledger. At 1/32 the exact-energy decisions reduce its peak from
2,076,519 / 2,061,595 / 2,060,683 bytes for lossless alone to
1,984,617 / 1,971,045 / 1,846,599 bytes for lossless plus INT8.
This compares modeled live retention and staging before charging
observation records, codec service, source rereads, or accelerator timing.

## Verification

The [exact-only run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49940116437)
and the [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49940319713)
agree on every shared policy and final error value. The prefix-only
policies also agree exactly with the corresponding archived parent
policies. The final replay checks 250 constructed suffixes and 15 policy
outcomes per map. It encloses the normalized gains for an independently
evaluated suffix, checks the coarse scalar intervals, and verifies the
final error of every committed full-map policy. Comparison with native
FP32 kernels, downstream outputs, and dynamically timed hardware remains
outside this experiment's scope. The [archive index](index.json) binds
the final capsule, both hosted logs, the parent comparison archive hash,
and 20 exact source blobs.
