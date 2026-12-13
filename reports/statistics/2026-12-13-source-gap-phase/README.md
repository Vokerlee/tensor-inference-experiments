# Complete source-gap phase evidence

Canonical source `f5a0f8e967e94f0cec23de3412d524c5caf7e1f6`, immutable tag
`research/source-gap-phase-20261213`.
[Run 49102562126](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49102562126)
and [job 151043801158](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49102562126/job/151043801158)
passed eight tests and the independent integer auditor on the first attempt.

Inputs are the complete unchanged
[cofinal source evidence](../2026-12-13-cofinal-quantizer-sources/README.md) and
[parent word-interval evidence](../2026-12-13-word-interval-envelopes/README.md).
Both archives and every member are byte-bound. Old scalar native/real extrema
are certified INPUTS; the new audit does not replay their producers or claim
to recompute all old word extrema.

All 184 old parameter types and all 38,808 old reduction rows are retained.
There are 29,083 exceptional and 9,725 nonexceptional rows. Every nonexceptional
row has one retained source representative and equal native/real possible-
failure flags. All 5,138 two-representative rows and all 5,632 native/real flag
disagreements occur in the exceptional class. These are counts in a designed
finite domain, not frequencies in neural-network activations.

The 223,907-byte `evidence.zip` retains eight complete files:

- `inputs.json`: both immutable parent bindings, source relation and full input counts.
- `types.json`: all original and fixed-control parameter records, 186 after
  deduplication; critical step, threshold, admitted gap/successor, highest cover
  and candidate regime flag are retained in source integer quanta.
- `checks.csv`: every original reduction ordinal/type/parent row, regime,
  retained-representative count and old native/real possible-failure flags.
- `witnesses.json`: 188 numerical programme records. Every admitted boundary
  retains its complete two-word source support and scalar/A/B encodings,
  including actual headers, codes, exact reconstructed values and strict flags.
  All-safe and matched full-FP32 examples explicitly mark selected points as
  incomplete enumeration and retain their independent bound or attained maximum.
- `controls.json`: references for ten fixed controls, including strict band
  boundaries, critical-scale recomputation, gradual subnormals, finite-source
  top, all-safe range and sparse semantic support in a wider container.
- `oracle.json`: independent method/counts and limits of the old-input reuse.
- `report.json`: revision, eight executed-file hashes, counts and claim limits.
- `audit.json`: independent result, four rejected corruptions and import checks.

The matched FP32 interval has 65,537 admitted words. It is not enumerated:
its two endpoints and an interior native witness are retained. The witness
attains the maximum of two fallback actions, whose upper bound is two. The
full-range all-safe control likewise uses a highest-cover halfstep certificate,
not an exhaustive source enumeration. Sparse-container support instead retains
its entire two-point set and is rejected as a full binary32 interval.

The auditor imports no candidate, producer, old numerical helper, NumPy or Torch.
It determines a regime flag by actual scalar-successor quantization, using
integer admission and quotient/residue/parity RNE, rather than the candidate's
gap comparison. It replays every new numerical record and all oldrow references.
Changed-regime, wrong-successor, erased-source-relation and omitted-row controls
are rejected. This finite check is not a universal proof or a novel general
constraint-solving classification.

At the canonical source, reproduce with Python 3.12.16 standard library:

```sh
python -m unittest discover -s tests -p test_source_gap_phase.py -v
python scripts/probe_source_gap_phase.py --output results/source-gap-phase
python scripts/audit_source_gap_phase.py results/source-gap-phase
```

The hosted workflow limits virtual memory to 256 MiB and the job to eight
minutes. Tests/producer/auditor limits are 45/90/120 CPU seconds and 60/105/135
wall seconds. No packages, models, caches or artifacts are installed.
`hosted.log.gz` retains the full log/capsule. `manifest.json` binds every member,
eight source files, log, tag, run and job. Local handling is text/bytes/metadata
only; verification time is not device or simulator performance or energy.
