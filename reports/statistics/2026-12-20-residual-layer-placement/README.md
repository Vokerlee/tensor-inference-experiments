# Does skip placement change a full-layer static dataflow?

The [SANA bank replay](../2026-12-20-sana-residual-bank-last-read/README.md)
reduces the resident reservation for two rows by overwriting a skip after
its last read. A full projected output in the [native SANA capture](../2026-12-02-sana-causal-projection-risk/README.md)
is M1024/K2880/N1152. The BF16 output occupies 2.25 MiB. This check compares
ways to reach a full-row consumer with 2 MiB of arguments, 2 MiB of result
memory and 64 MiB of shared backing. Budget sensitivities retain the same
geometry and arithmetic. The [ConvNeXt full-row archive](../../2026-12-04-full-row-accumulator.md)
supplies an independent M9216/K768/N192 geometry with smaller weights.
That case exercises the same declared row boundary, without replaying the
ConvNeXt receiver or its numerics.

## Matched boundary and strongest tested controls

All plans start with source, weight and skip available in backing. Each
passes equivalent BF16 residual rows to the same reader. The traversal
preserves ascending K within each output. No change of precision or
arithmetic is modeled. Charge once for skip data in all plans. A completed
panel sent through backing incurs its write and its subsequent read to
assemble a row. Local assembly holds completed panels until the row is
ready. K128 and N128 panels are padded at tails in the byte ledger.
Four 256-byte staging words are charged on the result side. A separate
gate vector and downstream compute are outside the cut.

The search covers every integer row-tile size, contiguous N-panel group
width and feasible pinned whole-K RHS count in the following three
static families. The row traversal retains the full LHS tile and streams
remaining RHS K-blocks. The panel traversal holds a full-K RHS group
and streams K-blocks of LHS across all rows. The row/K traversal loads one
LHS K-block for all N panels, retains full-width FP32 partials, and may
keep selected RHS panels pinned across row tiles. Each family compares
disjoint persistent skip and output ranges, reuse of persistent skip
addresses, and on-demand skip loads with no persistent skip reservation.
The whole-layer schedules include explicit backing and local row assembly.
Capacity counts reserved regions for the chosen mapping. It is not a
minimum over arbitrary event-level reuse, bank conflicts or DMA schedules.

## SANA at a shared argument budget of 2 MiB

| Result budget | Separate persistent skip | Reused persistent skip | Strongest tested on-demand skip |
|---|---:|---:|---:|
| 256 KiB | 83,197,952 B | 73,203,712 B | 33,456,128 B |
| 512 KiB | 56,066,048 B | 45,318,144 B | 33,456,128 B |
| 1 MiB | 40,239,104 B | 28,737,536 B | 28,737,536 B |
| 2 MiB | 28,737,536 B | 28,737,536 B | 25,722,880 B |

Entries are the minimum modeled backing traffic within each menu. At 1 MiB
persistent alias enables the local row route, but on-demand skip already
reaches the same traffic. At 2 MiB both persistent layouts reach their
local route with three row tiles. The best on-demand route also uses
three row tiles and pins two weight panels. Streaming K makes that argument
allocation fit while maintaining all nine FP32 partial panels in 1,576,960
bytes of result-side reservation. This saves 3,014,656 backing bytes versus
the best persistent plans. At 256 and 512 KiB the best tested on-demand
plan instead uses backing to assemble the row.

Changing the order also changes where FP32 accumulation lives. If the
row traversal keeps each full partial panel internal and all nonterminal
row/K partials go through result SRAM, the latter adds
(2\cdot22\cdot1024\cdot9\cdot512=207{,}618{,}048) SRAM bytes.
In that sensitivity case the saving requires a per-byte backing cost
over 68.9 times the incremental SRAM cost in a serial additive model.
If both already use SRAM feedback on every K boundary, that particular
difference is zero. Neither endpoint determines actual cycles or energy.
A port-and-retention schedule is needed to price the 10.49% backing-byte
reduction shown by the best on-demand layout.

The ConvNeXt geometry fits padded weights in 393,216 bytes. All three
policies can then achieve one source, one weight and one skip transfer
per padded element even with the smaller result budgets. This is the
compulsory backing count in the stated input contract. A local reduction
in result reservation cannot lower that count. The contrast is explained
by argument residency and the row-completion boundary, two variables that
an isolated residual-buffer comparison omits.

## Reproduction and limits

[Hosted run 50544132370](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50544132370)
archives the [full result](result.json). The script checks selected
streaming peak formulas by visiting all rectangular work items and
tracking live output and FP32 state. The first run
[50544066169](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50544066169)
omitted the row/K traversal. Adding it changed the best SANA layout at
2 MiB.

```sh
python scripts/residual_layer_placement.py \
    --sana reports/statistics/2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/report.json.gz \
    --convnext reports/statistics/2026-12-04-full-row-accumulator/results/full-row-native-20261204/report.json.gz \
    --output results/residual-layer-placement
```

This is a dimension-anchored dataflow comparison. It has no physical timing
or energy calibration. In particular it leaves open the case where skip is
already resident from earlier operations and cannot be reread at the declared
backing price. The test inherits bit preservation from the fixed local
arithmetic contract and does not rerun complete model tensors.
