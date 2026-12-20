# The SANA output projection after the attention quotient

The [attention replay](../2026-12-20-sana-attention-consumer/README.md)
ends with groups of three heads. The output projection needs the
concatenation of all 36 heads at width 32, followed by bias,
gating and addition of the original skip. The [captured block](../2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py)
identifies that dependency. The modeled output GEMM is 1,024 × 1,152
by 1,152 × 1,152. Its K axis has nine K128 packets. A group of three
heads supplies 96 neighboring columns, so one group alone cannot
supply the first full K128. Every K128 request waits for the relevant
neighboring groups, including the last group in its span.

The replay reproduces the previous QKV and quotient hashes first.
The extended comparison then conservatively uses one matrix context.
Q/K postprocessing may overlap earlier work, but score accumulation
starts after the last QKV matrix command. Every score or quotient
issue programs its current RHS within the same nonpreemptive
operation. A full output contraction keeps its accumulator through
all nine ordered K blocks and holds the array throughout. A partial
contraction returns FP32 to result SRAM before yielding and reloads
it before the next K block. The quotient return scratch can serve a
score reload while that quotient is still pending. Existing QKV,
attention and projection transfers share the modeled argument,
result, matrix and backing services.

Compare four declared output schedules with the same BF16 operands,
ascending K order, FP32 accumulator and final vector recipe.

- A full attention fence followed by resident groups of six output
  weight panels. This loads each projection weight once.
- A per-tile start after all heads of that tile are available.
  Three weight panels fit in the contiguous argument region
  released by QKV and disjoint from live attention scratch.
  This also loads each weight once and rereads the LHS by group.
- An early first-tile projection with no K issue until all its
  heads are ready. The remaining tiles use the fully fenced
  six-panel route.
- The same early first tile with a K128 issue as soon as its
  required heads are ready. The two early routes keep one 64-row
  cohort's FP32 state and each loads the output weights twice,
  once for the early tile and once for the rest. Comparing them
  isolates the value of the earlier head availability.

The early output uses an address range released by QKV, keeps
separate live attention regions, and charges the first tile's
partial result, reload scratch and output state. The original raw
skip is reread from its backed location before each corresponding
output panel's gate and addition. First full projection means
completion of all nine panels of the first 64 rows. Final output
includes all 1,024 rows. The comparison preserves the original
first-QKV and raw skip deadlines and compares complete attention
and projection times separately.

## Results

| DMA B/tick | QKV input placement | Projection schedule | First attention tile | First projected tile with skip | Final projected output |
| ---: | --- | --- | ---: | ---: | ---: |
| 32 | Backed | Fenced | 3,550,911 | 4,052,735 | 4,265,855 |
| 32 | Reclaimed result | Fenced | 3,368,255 | 3,870,079 | 4,083,199 |
| 32 | Reclaimed result | Early after all heads of tile zero | 3,368,255 | 3,497,663 | 4,147,711 |
| 32 | Reclaimed result | Early K128 | 3,440,767 | 3,471,103 | 4,121,151 |
| 256 | Backed | Fenced | 1,544,753 | 1,801,633 | 1,913,953 |
| 256 | Backed | Early K128 | 1,547,697 | 1,555,361 | 1,895,009 |

At 32 B/tick the fastest protected full output uses reclaimed QKV
inputs and the fenced projection. It saves 182,656 modeled ticks
(4.28%) through the projected residual output. First QKV is at
2,082,171 ticks against 2,223,099 and raw skip is unchanged at
1,199,112. The output projection has the same service inventory as
the backed fenced control, so the final saving carries through
from upstream placement. The early K128 route can start before
all heads and improves first projection by 26,560 and final
projection by the same amount against the matched early-full-tile
route. It remains slower at final output than the fenced winner.
It also delays the first complete quotient tile relative to that
winner. The early routes fetch 5,308,416 B of output weights rather
than 2,654,208 B, and reload 2,359,296 B of partial sums.

At 256 B/tick the backed QKV input still meets the original
first-QKV contract where forced reuse does not. Early K128 wins
among the tested backed schedules protecting original QKV and
skip, saving 18,944 ticks at final output against the fence.
It moves first projected output 246,272 ticks earlier, while
first complete attention is 2,944 ticks later. A contract that
also fixes the fenced quotient deadline excludes this particular
schedule. Thus earlier K readiness has a measurable tradeoff at
the exposed projection boundary; it is not a universal release
rule for all intermediate outputs. The experiment ends at the
self-attention residual, before cross-attention and the rest of
the block. It does not measure chip cycles or native-model error.

## Reproduction

Run at the [verified snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-attention-output-20261220).

```sh
python3 scripts/check_sana_attention_output.py --ports narrow --output /tmp/sana-output-narrow.json
python3 scripts/check_sana_attention_output.py --ports wide --output /tmp/sana-output-wide.json
```

[Hosted run 50672746648](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50672746648)
produced the [narrow](narrow.json.gz) and [wide](wide.json.gz)
replays with head-ready times, service inventories, schedules and
archive digests.
