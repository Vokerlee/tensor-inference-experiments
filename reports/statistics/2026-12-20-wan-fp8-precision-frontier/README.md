# Does an E4M3 pre-issue choice beat a fixed plan on captured Wan windows?

The [paid INT8 endpoint comparison](../2026-12-20-wan-endpoint-paid-paths/README.md)
left little projected latency benefit after charging conversion.
Here the question is whether a pre-issue E4M3 choice has an
advantage even with a free selector and a stronger static
format and placement menu. The
[learned Wan archive](../2026-12-17-learned-wan-receiver-admission/README.md)
supplies matched BF16 activations and prepared W8 coefficient
banks for three learned layers, two calls per layer, and a
total of 24 spatial and temporal pairs. Each uses one
128-column output panel.

## Arithmetic and receiver

Encode each learned coefficient column group once with a
covering dyadic E4M3 scale. Decode those same fixed weights for
the BF16 route, with an explicit BF16 representability check.
Use either two K128 products from the raw BF16 input or one
K256 product from the covering E4M3 activation packet.
The activation encoder uses the exact existing E4M3 nearest
codebook. Each fragment dot is evaluated on an integer lattice,
rounded to FP32, then added in the declared K order with FP32
rounding. The two paths therefore include the corresponding
change of accumulation granularity.

Normalize each returned vector across the 128 captured
channels with epsilon (10^-8). The primary contract caps
each normalized output's relative error at 1/128. The joint
contract also caps the relative error of the difference
between normalized vectors at 1/16. The reference uses original
BF16 activations and the common fixed decoded E4M3 weights.
Separately compare against the original W8 reference, to
expose any drift from weight preparation. W8 quality is
a prerequisite for carrying these conclusions over to a
deployment with that reference.

## Fixed controls and costs

Choose one format mask shared by the two temporal outputs.
Use all subsets of the nine spatial taps, all temporal plane
subsets and the causal-order suffix menu, including all-wide.
Grant the chooser both cached codes and on-demand conversion,
one or two argument slots, at most 32 KiB of local source
space and a 2 MiB operand arena including resident weights.
The raw input for all four frames remains available. Fixed
masks are optimized over both calls with labels available
as a favorable retrospective control. Also freeze a fixed
mask from the first call and verify the held call. The oracle
chooses a mask for each pair, under exactly the same numerical
and physical menu, without paying for an observation.

The model uses a common raw-source load, 256 B/tick port
service, one matrix issue every four ticks and ordered final
return and vector service. The paid profile charges two
32-lane passes to prepare a 256-input packet and a
32-lane partial rescale after each narrow issue. Cached
conversion shares the encoded source packet between both
consumers of its frame and tap. Padded E4M3 activation records
include four scale bytes per packet. RHS traffic includes two scale bytes per output column per narrow packet. Scale delivery to the arithmetic path is
assumed preavailable within the vector rescale service.
The cold profile also charges the selected resident format's
weight transport. A second cold control gives the BF16 path
the same compact weight transfer as FP8 and free expansion
of those weights on arrival. This isolates differences due
to activation format and matrix issue rather than the
choice of serialized coefficient representation.


## Results

The finite menu contains 542 masks. Under the joint receiver
contract, and with resident weights and free format work,
the oracle beats the best per-layer common mask on 18 of 24
pairs. The largest gain is 120 model ticks. Paying activation
preparation and partial rescale removes every one of those
wins. The best common route in that priced resident profile
takes 512 ticks per pair in all three layers. The oracle
matches it in all 24 cases.

When the cold path transports the actual representation of
the resident bank, the oracle beats the best fixed mask in
22 of the 24 joint cases. That opportunity disappears in all
24 cases when the BF16 path receives the same compact RHS
transport and expands it for free. Thus the cold advantage is
conditional on a difference in coefficient delivery. It is not
evidence of a runtime activation choice that still helps when
both paths share the cheaper transport.

The BF16 activation path with newly encoded E4M3 weights already
exceeds the original W8 RMSNorm budget on 16 of 24 pairs.
Across the full activation menu only nine pairs have any candidate
satisfying both contracts against that original W8 reference.
The strongest price comparisons therefore concern a common
E4M3 weight reference, conditional on validating such a bank
for deployment. The experiments do not supply a replacement
for the original checkpoint at the declared quality budget.

Separate ablations localize the modeled service boundary.
With resident weights, charging only preparation still leaves
a joint-contract oracle gain on 21 pairs, of at most 48 ticks.
Charging only the serialized partial rescale already removes
all gains over fixed. Four rescale ticks consume the four
matrix ticks saved by replacing two K128 issues with one
K256 issue in this schedule. The best common paid mask
can still finish at 512 ticks compared with 514 for all-wide.
The exclusion concerns the value of dynamic choice, under a
priced pipeline with a fixed two-tick benefit still available.

| Cost profile | Joint oracle wins out of 24 | Maximum gain against fixed, model ticks |
| --- | ---: | ---: |
| Warm, free preparation and rescale | 18 | 120 |
| Warm, preparation only | 21 | 48 |
| Warm, rescale only | 0 | 0 |
| Warm, both paid | 0 | 0 |
| Cold, format-sized RHS transport | 22 | 1,675 |
| Cold, identical compact RHS transport | 0 | 0 |

This identifies separate reopening conditions. A new warm
path needs a justified overlap or integration of partial
scaling before paying for a runtime classifier. A cold-path
claim needs matched static coefficient transport. Both need
an eligible weight bank and a receiver check against the
required reference. All timings refer to the declared
calendar for sampled N128 outputs.

## Reproduction

[Hosted replay 50693574871](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50693574871)
used Python 3.12.16 and NumPy 2.5.4 and produced [result.json](result.json),
including the frozen first-call comparisons and inherited weight checks.

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_wan_fp8_precision_frontier.py --output /tmp/result.json
```
