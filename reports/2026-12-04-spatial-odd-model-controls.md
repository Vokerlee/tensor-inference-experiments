# Direct 5-bit controls change the adaptive source comparison

Fixed 5-bit activation payloads nearly match the source size of the ordered
Haar policy and give more correct answers on the same recorded inputs. The
adaptive policy still removes matrix work and has smaller average logit error.
These are distinct outcomes; neither source-error certificates nor a mean
output error can replace task-level evaluation.

## Matched numerical experiment

Two complete ConvNeXtV2 Tiny runs reuse the existing 100- and 200-input sets,
original 1000-class head, native 224px preprocessing and all eighteen MLP-output
projections. They are new baseline measurements on already-used data, not new
untouched holdouts. Input manifests, processed tensor identities, checkpoint,
geometry, W8 descriptors and native output arrays match the earlier reports
exactly. Wrappers also restore the model's original outputs byte for byte.

Non-native paths use the same fixed W8 preparation, actual CPU INT8/INT32 K256
products, FP32 weight-step multiplication, binary activation rescaling and
ordered partial addition. Direct 4/5/7-bit values expand into those INT8 products;
no special odd-bit multiplier throughput is assumed. The comparisons reuse
prior direct6/8 and Haar outputs; those trajectories were not rerun.

## Task quality and concrete source layout

Source B prices each saved receiving call with the existing adaptive packet
layout or continuous K-major direct strips, including real tails and aligned
bursts. It is a storage inventory, not measured physical memory traffic or a
packed whole-model execution. Agreement counts refer to native predictions;
relative L2 covers logits across the input set.

| Inputs | Case | Row order | Correct | Native agreement | Logit relative L2 | Source B |
|---|---|---|---:|---:|---:|---:|
| 100 | native | - | 79 | 100 | 0.00000 | - |
| 100 | energy-t4 | ascending | 80 | 97 | 0.21326 | 543236864 |
| 100 | energy-t4 | leading-bit | 80 | 96 | 0.21903 | 557721472 |
| 100 | pot4 | - | 69 | 83 | 0.74115 | 437088000 |
| 100 | pot5 | - | 81 | 95 | 0.26982 | 544454400 |
| 100 | pot7 | - | 81 | 98 | 0.05903 | 758956800 |
| 100 | pot6 | - | 80 | 97 | 0.12691 | 651590400 |
| 200 | native | - | 173 | 200 | 0.00000 | - |
| 200 | pot6 | - | 174 | 193 | 0.12369 | 1303180800 |
| 200 | energy-t4 | ascending | 168 | 186 | 0.21730 | 1088178624 |
| 200 | energy-t4 | leading-bit | 169 | 186 | 0.21776 | 1116718016 |
| 200 | pot4 | - | 151 | 159 | 0.72385 | 874176000 |
| 200 | pot5 | - | 173 | 191 | 0.26330 | 1088908800 |
| 200 | pot7 | - | 172 | 198 | 0.05710 | 1517913600 |

On 200 inputs, direct5 and native both have 173 correct answers, but only 191
predictions agree. Relative to native, direct5 gains four correct answers and
loses four; equal aggregate counts are not output identity or population
accuracy equivalence. Exact Haar t4 gains five and loses ten relative to direct5,
while leading-bit Haar gains five and loses nine. On 100 inputs, both Haar
orders gain one and lose two relative to direct5.

Exact Haar source size is only 0.2236% below direct5 on 100 inputs and 0.0671%
below it on 200. Leading-bit Haar is respectively 2.44% and 2.55% larger.
The earlier approximately 16.6% reduction against direct6 remains numerically
correct but is an insufficient primary bandwidth comparison. Fixed direct4
compresses further but loses substantial task quality; it cannot substitute
for a matched-quality reference.

## Mean error and task decisions differ

On 200 inputs, exact Haar has smaller logit relative L2 than direct5
(0.21730 versus 0.26330), yet fewer correct answers (168 versus 173) and fewer
native agreements (186 versus 191). Input-dependent error direction and
classification margins matter. These observations do not establish which
mechanism caused each changed prediction, or a universal relation between
source error, logit error and accuracy. Direct7 has much lower logit error but
172 correct answers on these 200 inputs; small count differences need separate
population evaluation, not an asserted monotonic accuracy law.

## Remaining work benefit and evaluation boundary

Exact/coarse Haar still remove about 10.55%/10.49% of whole-model mathematical
matrix/convolution MACs. The modified projections account for 46.70% of that
mathematical work. These are not energy fractions. Direct5 removes no rows and
needs no Haar transform, three-stream error observer, row ordering or inverse.
On the 200-input exact trace, additional inventories include 6,298,650 inverse
N128 vector additions and 10,319,400 source compare/exchanges. Neither those
counts nor source integer-square counts identify a particular RTL circuit or
its energy. Payload bits do not automatically narrow the physical array links.

Consequently this experiment does not rank total device energy. It weakens a
general source-bandwidth/quality advantage for the present pruning-first
controller while preserving a real matrix-work tradeoff. The
[capacity study](2026-12-04-spatial-cohort-capacity.md) also finds that direct5
achieves the highlighted weight-programming crossing. Source preparation,
decoding, inverse service, dense output state, banking and physical costs must
all be included before claiming a practical advantage for the adaptive path.

## Verification and retained evidence

Independent artifact checks cover 16200 calls and 25952256 prepared W8 codes,
including modes, metrics, geometry and grouped-integer work inventories. They
do not independently reconstruct every hidden activation or rerun the model.
The matched comparison has 17 rows and zero input-hash overlap between the two
sets. Fifteen relevant wrapper/quantizer tests, one paired-logit test and eleven
packet tests pass; the latter verify all signed 5/7-bit payload codes and tail
padding. No checkpoint/data download, training or calibration was added.

[All raw outputs, modes, logs, audit records, pinned parameters and tables](statistics/2026-12-04-spatial-odd-model-controls/README.md)
are retained with source hashes. Actual process peaks were approximately
995/1172 MiB under 1800 MiB model caps, zero swap and two CPU threads. CPU
execution time is not interpreted as accelerator time or energy.
