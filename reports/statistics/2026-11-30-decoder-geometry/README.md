# Pinned image/video decoder shape profiles

Four clean-source meta executions at223a9aeb0bd1d9ae0a974a654caa3f98b151d1d5
record complete decode-path operators and independent dispatch FLOP checks.
No pretrained weights, numerical activations, quality, physical traffic or
energy were measured. The denominator excludes denoising/text components.

Files preserve exact configs, checkpoint revisions, input/output shapes and
every repeated causal convolution event. `index.json` contains compressed and
uncompressed hashes. Verify using `scripts/archive_statistics.py --verify`.

Reproduce with `scripts/profile_generative_decoders.py`; see
[method and commands](../../../docs/generative-decoder-profiles.md).
