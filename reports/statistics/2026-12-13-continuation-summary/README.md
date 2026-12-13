# Complete continuation-summary evidence

Canonical source: `74ec97e5e3464872b0894de37785d79edf528703`, immutable tag
`research/continuation-summary-bounded-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49052416162).

`evidence.zip` preserves every grid tape/domain/query and every binary-family
tape/query, plus producer provenance and independent rational audit. No sampled
query was substituted for a complete prescribed group. The FP32 group uses the
fixed selected words, not all 2^21 words. `manifest.json` binds all members,
executed sources, complete hosted log and the first failed run.

The first run passed eleven tests but failed at Git threaded-index provenance
before the numerical campaign. The repair restricts Git threads; the 256 MiB
process cap is unchanged. `first-failure.log.gz` retains its complete log.

Reproduce only in a suitable isolated environment, from the pinned source:

```sh
python -m unittest discover -s tests -p test_continuation_summary.py -v
python scripts/probe_continuation_summary.py --output results/continuation-summary
python scripts/audit_continuation_summary.py results/continuation-summary
```

Python 3.12.16, standard library only; no model, weights or external numerical
package. The hosted workflow records CPU/memory limits and complete logs without
cache or artifacts. Verification duration is not simulator or device performance.
The current low-disk workspace guard forbids local numerical replay here.

The finite checks do not prove the general state theorem, establish novelty,
measure physical packing, or demonstrate neural, speed or energy benefits.
