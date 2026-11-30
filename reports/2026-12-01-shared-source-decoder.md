# One quantized input for convolution and shortcut

## Question and scope

Can source compression remain numerically useful when all readers inside an
upsampling block receive the changed input? Earlier convolution-local trials
left the shortcut input unchanged, so they could not establish this property.
This experiment replaces each selected block input once, before its internal
readers split. Five nearest2/3x3 SANA DC-AE upsampling blocks are selected by
operator properties, including the last upsampling block before the remaining
residual blocks and RGB output convolution. Other decoder operators
and native convolution weights/arithmetic remain unchanged.

Four previously captured SANA Sprint inputs are reused. These are not a new
unseen validation set. Original outputs reproduce their captured references
exactly. Groups of 32 original-pixel channels use a current absolute maximum,
symmetric signed INT4 or INT8 codes, a power-of-two scale and nearest-even
rounding. Reconstructed BF16 values feed both convolution and shortcut. The
experiment does not execute packed integer convolution.

## Results

| Source format | Image PSNR, dB | Image relative MSE | Logical bytes including scales / BF16 |
|---|---:|---:|---:|
| Original | identical | 0 | reference |
| INT8/G32 | 47.893524 | 0.0000598974 | 0.53125 |
| INT4/G32 | 27.565574 | 0.00645957 | 0.28125 |

The logical ledger sums 457,179,136 source values over 20 block calls per
quantized case. Its BF16 reference is 914,358,272 bytes; INT8 plus assumed
INT16 scale exponents is 485,752,832 bytes, and INT4 plus scales is
257,163,264 bytes. This counts selected source edges across the four decodes,
not peak live storage, whole-decoder traffic or savings on every graph edge.

INT8 preserves substantially closer outputs than INT4 in this trial. Uniform
INT4 is therefore a weak fidelity candidate; an input-dependent controller
needs its own complete-output test. No acceptance threshold for generation
quality is established by PSNR. These results also do not rank the fixed
source codec against the different, consumer-local 24-convolution Winograd
experiments: operator scope, arithmetic and shortcut treatment differ.

## Independent checks and reproduction

Numerical source: clean experiments commit
`16815d0f3b7e422ec9d6f1438de81327b29a3b63`; engine unchanged at
`9c2c28692c37680d9707e3f3c601418af67579ce`. The archived report includes
checkpoint file hashes, the captured-input hash and seven declared script
hashes. The auditor verifies those scripts against the recorded Git commit;
this does not certify every transitive dependency.

The archive contains one JSON report and 15 byte-exact attachments: 12
per-input raw/image containers, captured inputs and their manifest, and the
run log. Independent NumPy code recomputes metrics, including both BF16
rounding steps in image conversion. It checks every selected block/input
call and recalculates logical code, channel-tail and scale bytes. Fresh
restoration of every attachment followed by numerical re-audit reproduces
the case CSV byte for byte. Source operands were not captured, so source
error and zero-group diagnostics remain recorded values rather than
independently reconstructed observations.

```sh
.venv/bin/python scripts/sana_shared_source_pilot.py \
    --inputs results/decoder-inputs-holdout-20261123 --count 4 \
    --output results/shared-source-decoder-reproduction
.venv/bin/python scripts/report_shared_source.py \
    --archive reports/statistics/2026-12-01-shared-source-decoder \
    --output results/shared-source-independent-audit
```

Restoring `reports/statistics/2026-12-01-shared-source-decoder` with
`scripts/archive_selective_reference_evidence.py --restore` recovers the
captured input bundle needed by the first command. Existing output paths
must not be overwritten. Per-input outputs and incomplete status are saved
immediately to limit evidence loss if a process is interrupted.

## Hardware questions still open

Packed storage is a ledger; this trial physically passes BF16 tensors.
Real savings require charging scale/tag streams, source retention while a
group maximum is determined, packing, bank scheduling, consumer scale
reconciliation and any retained alternate copy. Outside-block graph readers
are not rewritten. Neither array cycles nor device energy are inferred from
CUDA execution time. INT4 also implies no assumed doubling of physical K
beyond the specified BF16 K128 and proposed INT8 K256 modes.
