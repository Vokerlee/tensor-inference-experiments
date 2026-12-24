# Static certification of the LTX volume upsampler

[Convolution group](../../guide/topics/convolution.md) · [Capture identity](../2026-12-02-ltx-native-convolution-captures/README.md) · [Shape screen](../2026-12-24-narrow-filtering/README.md) · [Issue schedule](../2026-12-24-volume-return-layout/README.md)

## Decision

**Do not install a dynamic high-digit guard for this layer and contract.**
[The prediction](https://github.com/Vokerlee/tensor-inference-experiments/pull/4878)
was zero vulnerable central planes. All 64 plane and output-group combinations
pass the norm test on all 8192 columns. The sharper odd-integer test removes
no additional warnings. The strongest static alternative performs zero
protective splits. A runtime observer cannot reduce this count.

| Check on the eight central planes | Result |
|---|---:|
| Maximum transformed weight magnitude | 1476 |
| Largest 32 times column absolute sum | 1973088 |
| Largest reachable odd magnitude under the full code alphabet | 1973087 |
| Consecutive integer limit of binary32 | 16777216 |
| Direct filter-form comparisons, each with eight coordinates | 2048 |

## What was held fixed

Use call 033 of the archived decoder, a 256-input, 1024-output
three-axis upsampling convolution. Select this layer because it was
the sole eight-group candidate clearing the previous staged schedule.
This is a new fixed-weight test on a selected geometry, not an
independent sample of videos or layers.

For each output filter round each coefficient times 127 divided by
the filter maximum absolute coefficient, to nearest with ties to even.
Zero filters stay zero. The [reader](../../../scripts/ltx_return_weights.py)
matches the captured BF16 coefficients as FP32 bytes against the original
manifest. The [check](../../../scripts/check_ltx_odd_returns.py) uses
integer arithmetic even for scaling. Tap parities give eight buckets per
input channel. A sign transform gives the eight central prepared weights.
An independent direct signed sum checks every input channel of the first
filter in each group.

## Proof behind the threshold

A radix-32 high digit has magnitude at most 32. For a transformed
column w set S to 32 times its absolute sum. All possible partial sums
have magnitude at most S. Even in the worst allowed central column,
S is below 2^25. In that interval every even integer is representable by
binary32. If w has an odd entry, the largest possible odd sum is S
minus its smallest odd magnitude. Align all digits with the weights
and reduce just that entry by one. The aligned magnitudes 32 and 31
are attainable by inner sites of magnitude 127 and 124, respectively,
with the central signs. With no odd entries all sums are even.
The synthetic adverse column and all-even false alarm are controls
for this logic. On the noncentral planes the elementary bound
32 × 256 × 9 × 127 already suffices. The low digit has magnitude at most 16.

This certifies exact integer digit returns for the stated code and
binary32 addition or exact integer accumulation with binary32 conversion.
Operand delivery must be exact. Recombine after converting digit results
to integers. It does not certify reduced-precision partial reductions,
the quantized model's accuracy, cycle counts, other layers or an existing
chip. The chosen per-filter code is an experimental baseline.

## Provenance and reproduction

[Code revision](https://github.com/Vokerlee/tensor-inference-experiments/commit/b6bb2e767da5424ed021f326bcc640104b388b4a) · [Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51545418342) · [All group certificates](result.json).

Use the Python standard library. The default reads only the header and
one 14155776-byte tensor from the pinned public checkpoint via HTTP
ranges. A missing range or mismatched hash aborts the check. Alternatively
pass `--checkpoint` with the existing VAE safetensors file.

```sh
python3 -B scripts/check_ltx_odd_returns.py --output result.json
```

The report retains hashes and aggregate certificates. SHA-256 of result.json
is `b2db005d770de7c364f9e5b9d44d9dda7debc147d57779f93df6ef1d576c10f4`.
