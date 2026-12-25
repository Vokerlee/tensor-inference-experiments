# Can a single pass retain just two four-bit lines?

## Prediction before inspecting the coefficient values

Use the [archived SDXL decoder geometry](../../reports/statistics/2026-12-01-decoder-source-consumers/README.md)
and the checkpoint revision of the [trained RGB test](../../reports/statistics/2026-12-25-trained-rgb/README.md).
The geometry and spatial motif are development information. The test
uses a different operator, the last square 3 by 3 convolution in the
last decoder residual block, `decoder.up_blocks.3.resnets.2.conv2`.
Select only its weight and bias on revision
`462165984030d82259a11f4367a4eed129e94a7b`. No forward pass, new
checkpoint or selection over layers. Check the trace against event 158,
128 channels in and out, side N = 1024, stride one and zero padding.
If these premises fail, report the discrepancy.

**Prediction.** No one-visit program with 128 KiB of total
input-dependent state suffices to implement the operator below. This
is the payload of two lines at four bits per channel. The order can
depend on the observed inputs. No reread of the producer, regenerated
source or hidden spill is permitted. Prior outputs and metadata that
can be read again count toward the budget. The program can issue a
final output early only if it can no longer change. The input interface
supplies a complete channel vector per spatial visit. No fixed scan,
packet format or procedure for intermediate computation is assumed.

## Frozen numerical contract

The reference is a proposed W8A4 implementation on that graph, not the
original model. Take arbitrary finite BF16 inputs at the SiLU interface,
apply real SiLU then round to BF16 with ties to even. For each padded
3 by 3 patch choose the smallest integer exponent e in [−127,127] such
that every absolute value is at most 7 times 2^e. Round each activation
divided by 2^e to nearest integer, ties to even. Zero padding is exact.
Per output choose the largest absolute FP32 weight divided by 127,
rounded to binary32, as the scale a. Round the original weight divided
by a to nearest even and clamp to [−127,127]. A zero filter fails
the rank condition.

Use the exact integer dot j. Deliver the BF16 result of one
binary32 rounding of the exact sum a · 2^e · j + bias, then BF16
rounding, both nearest even. Require this result at the convolution
output before the residual add. Do not require the activation codes,
integer dot, scale or partial sums as additional outputs. The
guarantee concerns the stated operator interface. There is no claim
about perceptual quality, generation from a latent or physical latency.

## Falsifiers and controls

- Predict full column rank for **all four** corner taps after W8
  conversion, certified modulo 65537. Check separately by integer
  elimination or another exact certificate.
- Fix the four steps 2^−5 through 2^−2. For each output and each
  possible future tap, reserve channel zero as an anchor of code
  seven. Use the other 127 channels independently with codes zero
  through seven. Predict that a consecutive interval of their integer
  contributions is longer than any constant stretch of the rounded
  output over legal dot inputs, at all four steps. Use the conservative
  bound 7 times the weight absolute sum on the integer dot. A bound
  based on rounding error is sufficient. Direct boundary evaluation
  on the same contract is allowed.
- Predict at least 25 early lane response profiles obtained from zero
  and signed levels (n ± 1/4) times 2^−5 for n = 1 through 6, using
  attainable BF16 inputs to SiLU. Require that a cut of at least
  2N − 13 independent sites follows for every order. Challenge the
  combinatorial argument on small grids independently of the weights.
- Compare a raw raster buffer, a record preserving future dyadic
  rounding, and a software stripe schedule allowed to reread halo
  sites. Count extra input visits, storage, output obligations and
  conversion work separately. The one-pass exclusion cannot establish
  a need for new hardware once rereads or other stores are admitted.

A failed sufficient condition leaves the exclusion unresolved.
Retain that outcome without changing the tap, scale rule, arithmetic,
activation menu, input order class or checkpoint. Report the exact
assumptions of any weaker conclusion.
