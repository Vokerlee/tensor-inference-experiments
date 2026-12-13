# Complete native streaming-acquisition evidence

Canonical source: `b9cc8ce1b883553c03a5f2a382af7434a3879b6f`, immutable tag
`research/streaming-acquisition-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49055753327).

`evidence.zip` contains every early prefix state, every possible native future
transition from those states, every prescribed cancellation pair, all early
pair-separating witnesses and the complete frozen late-word cut tables. This is
lossless factorization of the declared query sets. It is not sampling of the
early cases or enumeration of all binary32 words in the late case.

The immutable earlier capsule supplies already verified native prefix outputs
for the late case. Its ZIP and family-member hashes are checked before use;
its old zero padding does not change those outputs. The new two cancellation
terms replace that padding in the mathematical K128 construction. Early cases
instead have new complete prefix/future tables using the existing independent
rational native oracle. There is no separate newly implemented numerical oracle.

`manifest.json` binds all four capsule members, six executed files, the earlier
capsule and complete hosted job log. `hosted.log.gz` retains that full log. No
failure occurred in this frozen run. Reproduce in a suitable isolated environment:

```sh
python -m unittest discover -s tests -p test_streaming_threshold.py -v
python scripts/probe_streaming_acquisition.py --output results/streaming-acquisition
```

Python 3.12.16 standard library only, no extra packages or models. Hosted process
limits are 256 MiB with CPU/wall timeouts and an eight-minute job limit. No cache
or uploaded artifacts. Local numerical replay is forbidden in the current
low-disk workspace. Verification time is not device or simulator performance.
The general bounds remain hand proofs; physical storage and novelty are not
established by these finite checks.
