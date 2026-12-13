# Complete late-tolerance dyadic profile evidence

Canonical source: `d9ff83797cfc21d23aa9452b00bbfd4c32afa783`.
Immutable tag: `research/dyadic-error-profile-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49070761875), job150943523018: success, eight tests and independent audit.
Python3.12.16; standard library only.

- `evidence.zip`: all six complete JSON members, including source/profile bindings,
  streaming states, merge trees, late contexts, limitations and audit metadata.
- `hosted.log.gz`: complete hosted job log, including tests, resource use and capsule.
- `manifest.json`: exact source hashes, retained-byte/member hashes and coverage.

The scalar table uses explicit positive/negative source-word pairs with one shared
profile. Both signs were executed and independently checked:65,026 source words
for each of two maximum code bounds give130,052 checked profiles, represented by
65,026 factorized rows and381,508 stored error fields. This is lossless evidence
factorization; it does not omit negative-source checks.

The remaining evidence contains36 merge cases,500 streaming updates,128 source
masks and896 late queries. All four deliberate corruptions were rejected.
No producer, core helper or old rational oracle was imported by the auditor.
It uses exact rational neighboring-grid distances and independent exponent bounds.

The compressed capsule is721,909 bytes, SHA256
`0d17aee2fa28d517d1ed25a549ef5c5d81e86e0bb3f27092e7f9b67de368c481`.
The manifest binds every member and all six executed source files.

Maximum observed hosted memory:17,276KiB for tests,57,656KiB producer,
80,184KiB auditor. CPU times:0.48s,1.92s,11.16s respectively. These describe
verification resources; they are not modeled accelerator time or energy.
No numerical replay was run locally. Source admission is normal BF16 or signed
zero; metadata retains subnormal errors as bit words. No matrix product,
trained-network quality test, native integer ISA or physical-energy claim.
