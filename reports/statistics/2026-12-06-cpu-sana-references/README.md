# Fresh complete CPU decoder references at128px and256px

[Index](index.json) preserves both completed reference runs. [Evidence](evidence.json)
binds six attachments: two small cropped-input/reference NPZs and all commands/logs.
No checkpoint, encoder, source activation tensor or duplicate repeat output is copied.

Each reference uses the pinned159,223,171-parameter SANA DC-AE decoder, with all
196 tensors converted from cached FP32 to318,446,342B of assigned BF16 state.
The largest mapped source tensor is37,748,736B; the largest converted tensor
is18,874,368B. No encoder parameter is allocated. Two repeats at each resolution
produce identical final bits and record all25 dense3x3 convolution geometries.

At clean source `842a5858ac99468c2dc677715393546d408ee10a`:

```sh
.venv/bin/python scripts/probe_cpu_sana_decoder.py --inputs results/decoder-inputs-20261123 --latent-size 4 --output results/cpu-sana-reference128-20261206
.venv/bin/python scripts/probe_cpu_sana_decoder.py --inputs results/decoder-inputs-20261123 --latent-size 8 --output results/cpu-sana-reference256-20261206
```

Use fresh destinations. Recorded commands cap memory at1800M, disable swap,
allow two CPU cores and keep model access offline. PeakRSS is1,012,044KiB and
1,251,848KiB respectively. Observed dense3x3 MACs are57,439,420,416 and
229,757,681,664; these are arithmetic counts, not measured hardware energy.

Latents are center crops of an existing32×32 decoder input after pipeline
scaling. This executes the complete decoder at a different resolution; it is
not a spatial tile of the original1024px image or a new prompt/quality sample.
The CPU reference is fresh and must not be required to reproduce old GPU bits.
Repeated equality covers these executions only. Quantization quality is not
measured by these reference-only runs. Five loader/integration tests pass.
