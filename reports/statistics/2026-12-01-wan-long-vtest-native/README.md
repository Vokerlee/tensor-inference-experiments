# Long native Wan2.2 sequence reference

Preserves161 consecutive OpenCV vtest frames193 through353, resized/cropped to128x128 with the exact archived ffmpeg arguments, original media/RGB hashes, posterior-mode latent and complete unchanged BF16 decoder output. These frame indices are disjoint from the earlier120–128 short test, but come from the same video and are not an independent dataset.

The capture retains the installed decoder source, immutable checkpoint identity, all native call geometry, bounded paired operand samples, logs and complete output arrays. Original RGB bytes and media hashes were checked against the baseline input array. Archive hashes and fresh restoration pass. Models remain external pinned inputs; no new model download is required for this campaign.

The sequence is a numerical feasibility/stress witness at a reduced resolution. It does not establish representativeness, generative task quality or target-chip timing/energy. CUDA elapsed time is not accelerator time. The native decoder has a long finite temporal dependency horizon;161 frames leave only a small interval beyond its startup influence. Persistent range-predictor state could require a different graph analysis.

Reproduce scripts/wan_decoder_capture.py at sourcea6b33080 with the archived media/source.json/frames.rgb and declared settings. Source snapshot/plain-int8-causal-cache-2026-12-01 is advertised; the capture report pins all numerical source hashes and installed VAE source. Baseline arrays use the original NCTHW output layout.
