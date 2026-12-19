# GRN/FC2 admission once producer service is charged

The [earlier GRN comparison](../2026-12-18-grn-retention-service/README.md)
feeds recorded prefixes and suffixes as an exogenous stream. Here the
stream begins at the preceding FC1 matrix operation, with GELU and the
norm update sharing vector service with FC2 preparation. The native
[timm MLP](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/mlp.py#L1168-L1237)
places GELU between FC1 and GRN and FC2 after GRN. The
[shared-port SANA replay](../2026-12-20-residual-k-service-calendar/README.md)
motivates checking both the first result and the drained cohort. The
nonlinear scalar barrier here gives a different dependency graph.

The test reuses 63 sampled rows in each of three archived ConvNeXt V2
blocks. FC1 produces the two N128 prefix panels and one suffix panel per
row. The prefix-then-suffix order is a modeled mapping, not a native
instruction trace. Full statistics use the saved image, with visibility
and service determined by the modeled phases. The code charges eight
ticks per matrix issue, four abstract vector service units per produced
value for activation and norm update, one source staging slot, and a
common 56 KiB arena. It compares a shared FC1/FC2 array and an independent
producer array. A shared array also has a control with eight ticks per
switch between producer and receiver. Raw and projection schedules use
the same matrix and vector service within each comparison.

## Which interval can hide the work?

The fixed raw plan waits for the reciprocal and issues three late
contractions per row. The prefix plan can start two projected head
terms when the prefix statistics are ready, with a fixed maximum number
of attempts. It still pays to encode and to assemble the final result.
The tail plan waits for the last FC1 activation, then attempts a row only
when preparation, projection, optional switch and encoding fit before
the reciprocal. This guard uses the declared service durations and the
start of the root phase. It does not need to predict whether the row will
encode successfully. It falls back to original BF16 when admission fails.

An unencoded FP32 pair is a stronger timing control. The offline audit
certifies both FP32 roundings jointly over the original reciprocal
interval against the same budget, using the same units for the errors
and reference norm. It certifies all 189 archived rows. The comparison
grants this certificate at zero runtime cost and retains and pays for
the wide pair. This is a timing comparison under a known certificate,
without a proposal for a free hardware checker.

## Results at two roots per model tick

Numbers below are final return ticks, identical in all three blocks.
For each family the reported plan is the quickest within the tested
attempt menu. The guarded limits that win on block 0 reproduce the
same result on blocks 1 and 2. These blocks share a capture, so the
comparison tests a held-block decision rather than model-level transfer.

| FC1 allocation | BF16 raw | Earliest-prefix compact | Guarded-tail compact | Guarded-tail FP32 |
|---|---:|---:|---:|---:|
| Independent producer array | 4,046 | 4,053 | 4,030 | 4,014 |
| Shared array, free switch | 4,046 | 4,081 | 4,030 | 4,014 |
| Shared array, priced switch | 4,054 | 4,097 | 4,030 | 4,030 |

On the shared array without a switch charge, the prefix compact plan
prepares a certified row but moves reciprocal readiness from 2,341 to
2,392. The tail plans leave the reciprocal at 2,341 and begin at 2,268.
One compact row fits in the 73-tick interval. Two FP32 pairs fit without
the switch charge and one with it. For the shared array with free
switching, first full return moves from 2,372 to 2,356. Compact and FP32
have the same first return. Their final returns differ because the wide
route completes the second admitted row early. Peak live storage in
those cases is 49,152 B for raw, 49,408 B for compact, and 50,176 B for
two wide pairs. Thus the useful change here is placement of work in the
root interval. The compressed representation uses less peak space than
two wide pairs, with a slower final return.

At eight roots per tick, only 19 ticks remain after the final activation.
Neither tail policy starts, and both exactly match raw. The exact two-row
matrix-only control exposes the same dependency. With shared service
and instantaneous roots the best raw finish is 8 issue units versus
10 for any nonzero early projection. Four root units give enough room
to finish in 10 with projection versus 12 raw. These controls enumerate
all issue permutations for their small, declared cut.

## Reproduction and limits

[Hosted run 50546402730](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50546402730)
archives the [complete result](result.json) with 450 cases, archive
identities and the two-row controls. The earlier prefix-only
[run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50546044320)
showed the contention that motivated the root-tail schedule. Before
publishing, the wide baseline's budget was corrected to use the lattice
of its rounded operands.

```sh
python scripts/grn_shared_producer_service.py --output results/grn-shared-producer
```

FC1 is a modeled producer for captured activations, not a recomputed native
forward. The model omits full-image timing, hardware measurements, and
the implementation price of admission and matrix context switches beyond
the declared service. The 16–32 tick gain with free switching is under
1% of the modeled cut and does not by itself warrant a hardware feature.
