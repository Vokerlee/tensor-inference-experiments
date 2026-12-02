# Complete LTX request work

`profile_ltx_pipeline.py` uses only the pinned local VAE, transformer and text
encoder configurations. It creates meta parameters, never loads numerical
weights, and executes component shapes without GPU/model-value computation.
No network download is performed. Configuration bytes, installed core source,
software versions and committed local import sources are retained.

Each component has two separate count paths: convolution hooks plus dispatched
explicit matrices/SDPA, and Torch's independent FLOP counter. Their totals must
agree. Linear projections retain M, K, N, parameter-independent MACs and the
existing hypothetical BF16/FP8 interface capacity counts. Projection hooks are
observed once despite the independent replay. Only the VAE decoder executes;
its instantiated model parameter count also includes unused encoder parameters.
Parameter inventories do not imply compulsory reads or target residency.

```sh
python scripts/profile_ltx_pipeline.py \
    --checkpoint /path/to/local/LTX-Video-0.9.7-dev/snapshot \
    --output results/ltx-request-shapes
```

Defaults profile the two nine-frame 128/256px numerical-control geometries and
the installed pipeline's 161-frame 512×704 default geometry. Each is evaluated
with denoiser batches 1 and 2, corresponding to no CFG and doubled classifier-free
guidance. Batch 2 includes positive and negative text prompt encoding. Both
cold-prompt and cached-prompt request totals are retained for 1, 2, 4, 8 and
50 denoiser calls. Cached prompts skip only text encoding; denoiser K/V
projections remain included. The installed default is 50 calls and guidance 3.
Short step-count scenarios do not establish valid distilled models or quality.

Custom shapes can be repeated with `--shape FRAMES HEIGHT WIDTH`; temporal
length must be 8n+1 and spatial sizes multiples of 32. Prompt tokens, frame rate,
steps and guidance batches are explicit options. Output geometry is checked
against actual meta decode. Model/precision suitability is not measured.

The denominator counts dense matrix/convolution mathematical work. It excludes
lookup/vector/nonlinear operations, scheduler, tokenization and physical memory
activity. Masked attention does not establish sparse-kernel work elision.
Component MAC shares are neither energy shares nor proof that a configuration
is compute-bound. The profile prevents applying a decoder-only improvement to
a complete generator without first establishing the relevant scope.

## Independent audit

```sh
python scripts/audit_ltx_pipeline.py \
    --campaign results/ltx-request-shapes \
    --output results/ltx-request-shapes-audit
```

This auditor uses only NumPy/stdlib helpers and never imports Torch or the
producer. It recomputes linear/interface counts from M/K/N, convolution counts
and output geometry from kernels/strides/groups/padding, T5 eager attention and
LTX self/cross attention from model configuration, and complete request totals
from explicit calls. It checks pipeline literal defaults from archived Python
source without importing it. Parameter inventories and third-party numerical
execution are inherited, rather than independently reconstructed.
