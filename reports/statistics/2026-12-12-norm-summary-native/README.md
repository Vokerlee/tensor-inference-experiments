# Complete upward binary32 envelope evidence

Hosted [run 49004511838](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49004511838),
job 150728803549, source `a7b76e086357c9aa0aaadc7d851a39d4ea81b28e`.
Immutable tag: `research/norm-summary-native-source-20261212`.
Python3.12.16 and the owning NumPy2.5.4 pin are recorded in the complete log.
NumPy is used only by the existing provenance helper; both arithmetic
implementations use the standard library.

- `evidence.zip`: complete `report.json` and independent `audit.json`.
  All512 edge operations with exact dyadic values and rounded words,
  all three norm families with source/weight words, prepared profiles,
  every individual/group product, minima, maxima and headroom flags,
  late/early scale traces and both scalar countercontrols are retained.
- `hosted.log.gz`: complete successful job log, including fourteen tests
  and the original restoration capsule.
- `manifest.json`: exact file/capsule/log hashes and source/run handles.

The ZIP has19,567bytes and two members. Extract it into an empty directory.
The immutable workflow regenerates the exact fixed cases and reruns the
independent ordered-word Fraction oracle without models, weights, caches
or hosted artifacts. The producer uses integer units2^-298 and integer
square roots. The oracle searches positive FP32 words using rational
comparisons and imports no producer algorithm.

All numerical execution used bounded standard hosted CPU. Local work only
read, retained and hashed bytes. The producer took0.16s/41,096KiB peak RSS;
independent audit0.10s/19,696KiB. These are reference-validation resources,
not accelerator latency, live norm-acquisition cost or physical energy.

The arithmetic reference has gradual underflow and rounding toward positive
infinity. Its statements do not cover FTZ, arbitrary custom arithmetic or
execution on a GPU/chip. Infinity is an allowed conservative internal bound;
NaNs, negative metadata and0*infinity are rejected. The prepared norm roots
are exact upward references, not an implemented hardware norm pipeline.
