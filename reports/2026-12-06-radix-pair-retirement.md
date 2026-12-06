# Exact radix256 reconstruction can use the existing FP32 output interface

A strict row-paired receiver reconstructs two INT8 dot parts before applying
source and weight scales. It needs one additional N128 FP32 partial register,
not two full spatial-row planes or a wider matrix-output interface. The arithmetic
identity is established floating-point reasoning; this is a compatibility and
state control, not a new codec or an energy/quality result.

## Arithmetic and lifetime contract

Let a be a K-element integer input, each entry in[-32639,32639], and W a K by N
INT8 matrix, with K<=256 and N<=128. Balanced radix256 decomposition gives
a=l+256h, where l and h are signed INT8 vectors. Define the integer dot vectors
L=lW and H=hW. Each product sum has absolute-sum bound128*128*256=2^22, so
IEEE FP32 products and accumulations represent these integer dots exactly.

The high-part multiplication by256 is an exact power-of-two scaling. Therefore
one nearest-even FP32 addition, `FP32(256*H + L)`, equals a single FP32 conversion
of the exact integer aW. Scale factors must follow this merge; independently
scaling the two parts introduces a different rounding graph. This argument
assumes the specified IEEE operations and does not transfer unverified to
custom accumulator arithmetic.

For each spatial row, issue its low dot and then high dot under the same weight
context. Retain the low output vector until high arrives; scale and add into
the caller-owned writable matrix-result vector. A two-bit presence mask handles
missing parts or an all-zero row. The output must be consumed before buffer
reuse. Integer zero is canonicalized, so arbitrary negative-zero storage bits
are intentionally outside the exact-bit contract.

The receiver owns4*N bytes, at most512B. The ordinary512B result vector remains
caller-owned. Masks/control, exponent history, source preparation and the online
inverse collector are separate reservations. A part-major issue order would need
more live partials; this one-row bound cannot be applied to that order. Both
actual nonzero dot parts remain charged as matrix work; the cheap merge does
not eliminate their input/output bandwidth.

## Executed check and scope

The [complete evidence](statistics/2026-12-06-radix-pair-retirement/README.md)
preserves1,566,696 uniform-dot cases covering the entire wide integer domain,
six signed INT8 weights and four K lengths. Another147,456 cases cover directed
rounding boundaries and cancellation. All merged FP32 words match once-rounded
exact integer oracles. Four unit tests additionally check real random INT8 matrix
products, masks, order, partial-register size and invalid inputs. All25 affected
tests pass.

Synthetic cases are not a full-network intervention. This control only removes
one unnecessary assumed interface change from the producer-coded comparison.
Next verify a bounded producer coordinate stream against existing code/exponent
identities, then price the complete source/frontend/weight/result paths against
[the stronger raw schedules](2026-12-06-joint-raw-schedules.md) and transformed-code
materialization. More matrix vectors can still outweigh narrower source storage.

At clean publiccf3090bb, using a fresh destination:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_radix_pair_retirement.py --output results/radix-pair-retirement-20261206
```
