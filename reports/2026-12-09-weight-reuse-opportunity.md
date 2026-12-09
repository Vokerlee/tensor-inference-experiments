# Weight reuse: distinguish interfaces and price the alternative loop order

This screen reuses existing diffusion geometry reports. It asks how much
additional cross-request weight reuse can change under explicit memory and
matrix-port contracts. It does not propose a new batching algorithm or execute
a new neural network. All counts concern recorded Linear calls, not an entire
generation pipeline.

## Two different ledgers

For a matrix with M rows, K contraction values and N output columns, let b be
the operand bytes and B the number of independent compatible requests.
The logical ledger charges one source read, one weight read and one FP32 final
output. Separate and pooled request payloads are

    L_separate = B (b MK + b KN + 4 MN),
    L_pooled   = B (b MK + 4 MN) + b KN.

This assumes weights can be reused across the entire matrix. It excludes
partial results, repeated operand reads and scheduling constraints.

A separate resident-panel ledger uses K_tile = 256/b, N_tile = 128. Each
padded weight tile is 32768 bytes. Every row consumes 256 input bytes and
returns 128 FP32 values (512 bytes) for every K/N tile. A declared single-buffer
schedule keeps one result panel across contraction tiles. With 2 MiB argument
and 2 MiB result storage, its row capacity is

    R = min(floor((argument_bytes - 32768)/256), floor(result_bytes/512)) = 4096.

For Q = ceil(K/K_tile) ceil(N/128), weight payloads are

    W_separate = Q B ceil(M/R) 32768,
    W_pooled   = Q ceil(BM/R) 32768.

Both charge the unchanged Q BM (256 + 512) bytes of source and array returns.
R is a chosen blocking capacity, not a physical restriction M <= 128 or a
proof that every good schedule must reload weights after R rows.

## Four-request screen

The following BF16 rows give saved fractions within their respective ledgers.
Their denominators differ; they cannot be subtracted or treated as energy.

| Recorded geometry | Logical payload saved | Resident-panel interface payload saved |
| --- | ---: | ---: |
| SANA Sprint 1024, all recorded denoiser linears | 24.1922% | 3.7707% |
| SANA Sprint 256, all recorded denoiser linears | 57.1305% | 19.5695% |
| Wan, small recorded latent shape | 63.4121% | 11.8614% |
| LTX 9x128x128, one branch, three projection families | 73.8462% | 42.8571% |
| LTX 161x512x704, one branch, same families | 16.2712% | 0% |
| LTX 161x512x704, two branches, same families | 9.1255% | 0.0713% |

The Wan profile is a small shape case, not a full-resolution video benchmark.
The large LTX row counts are 7392 and 14784 respectively. The three selected
families cover 48 FFN-output, 48 self-attention-output and 48 cross-attention-
output projections; other operators are excluded. Both BF16 and one-byte
operand scenarios, all nine recorded geometries and every operation are retained.
The one-byte case is not a measured equal-quality quantized network.

## A stronger alternative must remain in the comparison

A K-outer loop can retain a weight tile while processing all M row strips,
placing partial results in general memory between contraction tiles. This
screen adds an explicit full-spill alternative. If r rows exceed local result
capacity, its additional read/write payload for one output panel is

    P(r) = 2 r 512 (ceil(K/K_tile) - 1),

and zero otherwise. Multiply by ceil(N/128) for all output panels. Separate
requests pay B P(M); pooled requests pay P(BM). A more selective spill schedule
could be cheaper; this is a constructive comparison, not a minimum-spill bound.
An operator with only one contraction tile has no intermediate spill.

For the pooled resident versus pooled K-outer alternatives, let delta_W be
avoided weight-programming bytes and delta_P additional general-memory bytes.
Let e_W and e_P be their respective energy prices per byte. Ignoring other
differences, K-outer is preferable exactly when

    delta_W e_W > delta_P e_P.

For the large LTX BF16 projection families the aggregate price threshold is
e_W/e_P > 129.9375. Their largest pooled partial-panel reservations are
15,138,816 and 30,277,632 bytes. Fitting such a panel does not reserve remaining
model state or prove port throughput and overlap. Actual prices/programming
rates were not supplied or measured. Consequently the resident-panel result
does not rule out an off-chip or expensive-programming benefit from batching.

## Conditioning and existing mechanisms

Recorded M <= 4 calls represent 3.5862% of SANA linear weight elements but
only 0.001999% of its 1024 denoiser MACs; Wan gives 1.3378% and 0.005763%.
Small MAC share does not by itself determine their energy significance.
Names and shapes alone do not prove that these branches can be hoisted.

Useful existing controls include
[DiT-Serve's denoising scheduling](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/Archive/EECS-2025-46.pdf),
[vLLM-Omni compatibility and batching](https://github.com/vllm-project/vllm-omni/blob/e25c9682a7315d9ecccb9c17266f21f2a0b31f81/docs/design/feature/diffusion_continuous_batching.md),
and [MixDiT's prepared precision/reordering](https://jinuhwang.github.io/papers/2025-cal-mixdit.pdf).
[SGLang's AdaLN plan cache](https://github.com/sgl-project/sglang/blob/5db474a0069a2f1dbf2890c58c00d93f7246f225/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_adaln_cache.py)
already reuses a streaming weight pass while retaining original per-plan GEMM
shapes. Reordering cache construction and concatenating arithmetic calls are
different transformations. Numerical equivalence needs separate verification.

## Evidence and limits

[Complete statistics and independent replay](statistics/2026-12-09-weight-reuse-opportunity/README.md)
cover 18 scenarios and 3268 operation ledgers per version. Input profiles and
all source versions are hash-bound. Initial and stronger follow-up results are
both retained. No weights, packages or activation captures were downloaded.

Neither ledger prices SRAM accesses, DRAM transactions, transform preparation,
mode switches, arrival delays, retained request states or a complete quality
trajectory. No energy saving, novel scheduler or universally superior loop
order is established. The useful outcome is a precise interface distinction
and a conditional programming-versus-spill price boundary.
