# LTX result addresses keep four weight passes without residual relocation

The [joint ingress and result frontier](../2026-12-20-ltx-ingress-result-cut/README.md)
achieved four cold RHS passes for each of two LTX upsampling convolutions.
It required coordinate-based omission of padding stripes and relocation of
213,248 B of residual data. Its result reservation was exactly 2 MiB.
This audit asks whether the four-pass order survives aligned address
placement and whether exact reuse can remove the relocated residual.

## Address and service contract

Reproduce the two archived layers, their arithmetic, contiguous raster
partitions, matrix traversal menu, normalization and activation bridge,
and exact residual addition. The inherited ingress checks still verify
the archived BF16 padding. Results of the inverse map belong to distinct
spatial patches. The model executes all matrix returns for a batch, then
the ordered inverse pass for its patches. For each patch require that
the entire transform-domain input remain live until its inverse has
finished. Retain the output patches until the existing batch handoff.

Make explicit base addresses for the raw ring, current capture, encoded
arguments, FIFO payload and staging, coordinate head and RHS slots.
The large argument regions and every RHS slot start at 4 KiB boundaries.
FIFO staging and its header keep their separate native stripe and bank
word alignments. Result regions start at 4 KiB boundaries, apart from the
256 B residual relocation stage. This is a declared placement granularity
in the modeled scratchpads. The original circular bank and byte-service
checks still apply. The test reserves another 4 KiB result queue for a
neighboring client. It allocates that space separately and assigns it
no port traffic in this experiment.

The exact reuse plan reserves a separate FP32 output region for the
first patch. The next output occupies the beginning of the previous
patch's transform region after its last read. A transform-domain patch
has 46 planes and an output patch has 16 spatial positions. Both use
the same number of channels. The address audit checks every new output
against every still-live input and preceding output. It requires the
output start to be beat-aligned and charges one address update tick
per patch. No additional read or write of output values is prescribed
by the alias. The choice of addresses depends only on the batch order.

Apply the same alignment, queue and available argument credits to raw
ingress, static coordinate omission, exact residual relocation and
last-read reuse. The separate-address controls try relocation of
217,088 B and 221,184 B, respectively one and two extra result pages
above the rounded-down original spill. The first is insufficient for
the relocation-stage and queue alignment in a 12-patch batch.
An optional sensitivity adds a fully serialized write and read of the
FP32 handoff on backing to every plan, charging both endpoints. It
adds 24,576 ticks per convolution and tests the opportunity when the
handoff cannot read directly from the assigned result addresses.

## Results

| Plan | Residual moved | Cold passes per convolution | First convolution and bridge | Final output |
| --- | ---: | ---: | ---: | ---: |
| Published layout without page and queue charges | 213,248 B | 4 | 1,640,474 | 3,268,660 |
| Physical raw, separate results | 0 B | 5 | 1,764,206 | 3,516,124 |
| Physical raw, reused results | 0 B | 5 | 1,764,254 | 3,516,220 |
| Physical geometry, separate results | 217,088 B | 5 | 1,762,782 | 3,513,276 |
| Physical geometry, separate results | 221,184 B | 4 | 1,640,666 | 3,269,044 |
| Physical geometry, reused results | 0 B | 4 | 1,638,986 | 3,265,684 |

Times are model ticks. The phase with 12 patches reserves
1,953,792 B of results and at most 2,093,568 B of arguments
under exact reuse. That leaves 140 KiB in the result arena
and 3.5 KiB in the argument arena. Each layer still uses
four 12-patch batches. Relative to the aligned four-pass
relocation control, removing the residual transfer pays for
the address updates and saves 3,360 ticks. Relative to the
aligned raw control the pair saves 250,440 ticks. The
serialized handoff adds the same 49,152 ticks to both
final times and preserves their ordering.

Keeping raw ingress misses the four-pass boundary even when
the inverse result addresses can be reused. Reducing the
result reservation and omitting deterministic zeros solve
two different capacity constraints. The reuse witness is
for the fixed SFC46 and raster menu, a batch barrier, the
stated alignments and the existing inverse read order. The
address audit is separate from the archived BF16 padding
check. It does not measure chip cycles, energy, end-to-end
video latency or a concurrently active neighbor queue.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_physical_result_layout.py --case physical_reuse --output /tmp/ltx-addresses.json
```

[Hosted run 50677918753](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50677918753)
at [snapshot/ltx-physical-result-layout-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-physical-result-layout-20261220)
produced the programmed address ranges and
[reuse](physical_reuse.json.gz), [larger exact spill](physical_larger_spill.json.gz),
[smaller exact spill](physical_separate.json.gz), [raw](physical_raw.json.gz),
[raw with reuse](physical_raw_reuse.json.gz) and [published control](frozen.json.gz)
replays.
