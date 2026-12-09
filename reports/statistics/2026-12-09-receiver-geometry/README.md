# Receiver-geometry observations

`report.json.gz` preserves all 1,440 records, eight summaries, source hashes and
input capture hashes. `index.json` verifies compressed and uncompressed bytes.
The producer was run from clean public commit
`1c530349a4a76af29e812e60cd0ece926e8823fe`; no model was loaded or downloaded.

The input captures are already archived under
[`2026-12-04-attention-mass-transfer`](../2026-12-04-attention-mass-transfer/README.md).
They come from one image at two resolutions. Repeated heads, layers, key tiles
and group counts are correlated observations, not independent task examples.

From a clean checkout with the pinned NumPy dependency:

```sh
python scripts/profile_attention_receiver_geometry.py \
    --parent reports/statistics/2026-12-04-attention-mass-transfer/results/attention-mass-transfer-v2-20261204/report.json.gz \
    --capture-root reports/statistics/2026-12-04-attention-mass-transfer \
    --output results/receiver-geometry-replay/report.json
```

Use a fresh output path. This command profiles V geometry only; it does not
substitute quantized computation or measure task quality, timing or energy.
