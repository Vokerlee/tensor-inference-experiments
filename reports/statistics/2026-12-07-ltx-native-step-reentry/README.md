# Complete native LTX step reentry with streamed weights

[index.json](index.json) binds the complete statistical report from clean
source revision `134d71bd`. Step21 is reentered from the existing after-step20
latent of the byte-repeated native9-frame256×256 capture. All48 transformer
blocks, the final projection, original classifier-free guidance and the
original Euler update execute. The resulting FP32 latent matches the saved
after-step21 bytes exactly; maximum absolute discrepancy is zero.

This is new whole-step execution evidence. Earlier consecutive captures ended
before the last selected FFN projection and verified sparse operand anchors.
Step21 was not one of those sampled projection steps0/24/49. It remains the
same original clip/prompt, with an already recorded after-step trajectory,
not a new independent prompt or quantized-network quality result.

## Provenance and schedule

The checkpoint remains `Lightricks/LTX-Video-0.9.7-dev`, revision
`2101082f5eb5540770a2df43747feadb6f69b889`. Existing transformer files and scheduler
configuration are newly hashed against the native parent. The loaded1,215
parameter tensor hashes are retained. The installed pipeline and transformer
source hashes must match the original capture; current scheduler source is
also hashed. No decoder or text encoder is loaded.

Reconstruct all50 native timesteps using the installed pipeline helpers,
original geometry, full sigma sequence and pinned scheduler configuration.
Every timestep matches the original capture. Enter the original index21;
do not reinterpret its shifted timestep as a new short schedule. Native
CFG3.0, guidance-rescale0 and frame-rate25 are preserved. For this deterministic
first-order Euler scheduler no prior solver history is needed beyond the
previous latent and the original schedule position.

The report records output identities for the transformer prediction, guided
prediction and resulting latent. It persists no new activation or output
arrays. Hash-checked old latent/prompt attachments and pinned weights are
required locally for reproduction; no new model download is performed.

```sh
.venv/bin/python scripts/replay_ltx_native_step.py \
    --parent results/ltx-portable-native-projections-v2-20261202 \
    --prompt results/ltx-portable-native-prompt-20261202 \
    --step 21 \
    --output results/fresh-ltx-native-step21-reentry
```

Use a fresh destination and explicit resource guards. The original source
revision remains on `origin/dev`. Whole-step equality does not independently
prove every hidden tensor equal under arbitrary internal changes. Here the
native graph/math are retained while parameter residency is streamed. This
is the prerequisite for a future quantized intervention, not that intervention.

## Resources and verification

[Resources](resources.json) and actual [logs](logs/) preserve the complete
run and11 focused tests. Tests cover static/dynamic timestep shifting,
first-order isolated-step equivalence, complete native timestep validation,
attachment integrity and existing streamed-loader/anchor behavior.

The run uses3GiB/no swap/two CPUs, half the GPU allocator and a live4GiB
Windows-host disk guard. Peak resident parameter bytes are843,350,272; total
loaded native parameter bytes are26,085,138,688. GPU peak allocated/reserved
bytes are891,025,920/908,066,816. Host process high-water mark is1,461,900KiB.
Checkpoint hashing/streaming reclaims against the3GiB cgroup cap, with382,028
max events and zero OOM/kills. This is bounded page-cache pressure, not an
absence of pressure. No CUDA runtime is interpreted as accelerator speed or
energy. No full50-step rerun, additional checkpoint, persisted tensor copy or task-quality
claim is introduced.
