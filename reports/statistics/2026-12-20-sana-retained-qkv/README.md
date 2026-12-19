# Keeping normalized SANA rows across QKV weight groups

The [native-receiver replay](../2026-12-20-sana-native-receiver/README.md)
showed that the complete-K layout must save 2,227,968 DMA bytes to
have a chance of matching the prior K-window schedule. This check
gives every upstream layout the same opportunity. After LayerNorm,
a prefix of the normalized rows can stay in a reserved part of the
2 MiB result arena. Its storage and each of its five subsequent
reads use the 256 B/tick result port. The other rows go to backing.
Each retained row uses 2,304 B throughout and replaces six counted
DMA transfers with result-port transfers. Retention uses the
upstream residual footprint and stage reservation simultaneously,
so the largest legal prefix can differ between layouts.

Both retained and backed controls use the same timed QKV schedule.
An M128 activation tile shares the 2 MiB argument store with six
N128 panels of weights. The matrix preserves increasing K for
each output tile and reserves only one near-core live accumulator
context. DMA and result reads of the normalized tile may overlap.
Each output tile consumes one of two reserved transfer slots through
FP32 return, BF16 cast and backing delivery. The receiver starts
after the producer phase and uses the same matrix engine. The
Q/K normalization and export suffix stays priced as in the
parent replay. The cut ends before the global score contraction.

The audit accounts for shared resources and verifies unchanged
projection issue counts, RHS DMA and programming, as well as equality
between the removed backing traffic and added result-port traffic.
It compares the same three dispatch policies and source quotas of
2, 16 and 128 rows, with or without the maximum legal retained prefix.

## Same-cut completion

The table gives the best tested total for each retention option,
with the retained row count in parentheses.

| Shared DMA | Layout | Backed rows only, ticks | With local retention, ticks (rows) |
| ---: | --- | ---: | ---: |
| 32 B/tick | K windows | 2,894,216 | 2,863,851 (139) |
| 32 B/tick | Complete K | 3,629,827 | 3,339,183 (751) |
| 32 B/tick | Weight stationary and row reassembly | 3,550,840 | 3,230,072 (824) |
| 256 B/tick | K windows | 1,322,089 | 1,316,579 (125) |
| 256 B/tick | Complete K | 1,253,038 | 1,252,590 (639) |
| 256 B/tick | Weight stationary and row reassembly | 1,448,306 | 1,427,624 (824) |

At narrow DMA, the quickest complete-K variant moves 10,381,824 B
of normalized-row traffic off DMA. This is more than the old
necessary margin. The strongest K-window comparison also changes
when given retention and the same retimed QKV phase. Even the
smallest complete-K resource lower bound across the tested
reservations is 2,891,024 ticks, above the feasible K-window
schedule of 2,863,851. This bound permits ideal overlap with
unchanged DMA inventory. Matching the K-window witness would
require another 869,536 DMA bytes to be removed from that
best-floor complete-K inventory. The same bound does not
separate the reassembly alternative.

At wide DMA, retention at the quickest complete-K setting saves
448 ticks over the best backed control. Its result reservation is
2,095,872 B versus 333,312 B without retention. The memory has
more value on the narrow port in this comparison. The model
retains a prefix and keeps its reservation throughout QKV. Bank
reassignment, finer lifetime sharing, wider QKV weight groups
or moving the score contraction into the phase can change the
comparison. No new native numerical output or device timing is
measured.

## Reproduction

```sh
python3 scripts/sana_retained_qkv.py --output /tmp/sana-retained-qkv.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50553306788)
and [complete schedule evidence](result.json).
