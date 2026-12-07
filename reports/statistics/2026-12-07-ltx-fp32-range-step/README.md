# Complete-step FP32 range/reciprocal variants

All48 blocks execute after the same native step byte gate. The original folded
A9 path bitwise matches its prior complete-step prediction/update/latent and96
source/weight/output projection identities. New A8/A9/mixed9/8 paths use FP32
endpoint scales and rounded/decremented reciprocals without changing the
required dot/backend or offset algebra. All work/error/hash records are retained.

The analysis sums declared source-observer and code-array work. It does not
cost a circuit, prove a sparse folded implementation, or measure energy. The
validation attachment records262 passing tests and bounded execution resources.
No models/activation/output arrays. Verify all four compressed JSON payloads
with `scripts/archive_statistics.py --verify --output` and this directory.
