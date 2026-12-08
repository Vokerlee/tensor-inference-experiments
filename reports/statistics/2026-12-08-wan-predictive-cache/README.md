# Known predictive quantization with a bounded current-source error guard

[Index](index.json) preserves four complete payloads: fixed/guarded pair curves,
the FP32-based observer, its integer-word replacement and the independent audit.
[Evidence](evidence.json) binds all prototypes/helpers, historical dependencies,
resource records, per-cell errors/modes and matched-rate static controls.

Twenty-one old native calls provide 3,808 unique last-current-frame cell pairs.
Closed-loop residuals use the decoded anchor; open-loop comparisons are offline
ablations. No original full-precision anchor is required by the closed-loop
deployment contract. Candidate reconstruction explicitly casts to BF16.

The final observer operates on BF16 words and bounded integer intervals.
Its six-fractional-bit case needs at most a twenty-bit squared-norm accumulator
under the declared rejection bounds. The independent exact-integer oracle
screens all 65,280 finite BF16 words with identity/neighbor/sign-flip cases:
587,334 accepted interval rows pass, 196,014 out-of-domain rows are rejected,
and four nonfinite rows are rejected. This is not exhaustive over mixed rows;
real mixed source rows additionally pass a FP64 oracle.

All 11,424 selected real guard rows agree between observer versions. The guard
certifies current **source-cell SSE** only, not receiving-output or task error.
Storage is a declared aligned budget, not an implemented persistent-cache layout.
All unfavorable policies and same-budget independent mixed-width controls remain.

Reproduction needs the old source archives and initial layer selection from the
[exact-code cache screen](../2026-12-08-wan-cache-code-deltas/README.md), plus
`scripts` on `PYTHONPATH`. Run the pair screen, the two guard versions and the
audit with their immutable output paths and standard resource limits. Helper
files must stay beside their importing prototypes. No weights/new capture is needed.

[Interpretation](../../2026-12-08-wan-predictive-cache.md).

[Code-body opportunity](selection-ceiling.json) independently sums every
selected residual width before metadata. At six fractional guard bits, only
5,488 code bytes can be removed from this sample. Its preserved pricing script
reads the complete compressed observer payload directly; no campaign rerun or
model is required.
