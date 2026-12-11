# Hosted replay of the finite support experiment

The `Support algebra` workflow validates one complete commit SHA on a standard
GitHub-hosted Ubuntu runner. It runs manually with `source_revision`, or on
pushes to `ci/support-validation-*` using that pushed commit. This allows a
workflow and pending sources to be tested before their separate PRs merge.
It checks out only the support scripts,
their direct file-evidence helpers, the test file and dependency-pin metadata.
It does not initialize the engine submodule, build CUDA, load models or fetch
numerical captures.

The three numerical stages run sequentially: the real producer, the independent
integer-vertex replay of its report, then analytical-anchor and corruption tests.
Each process has a 512 MiB address-space limit, a 240-second CPU limit and a
300-second wall limit; the complete job has a twelve-minute timeout. These are
hosted-test resources, not target-accelerator performance measurements.

NumPy's pin comes from this repository's requirements. Pytest and its four
dependencies come from the engine requirements at the existing gitlink SHA.
The workflow selects those exact pins without installing Torch/CUDA or
duplicating engine requirements. NumPy is needed by the producer's transitive
file-digest helper import; the independent auditor does not import it.

The run log retains Python/package versions, resource usage, source hashes,
auditor output, test output and the complete small producer report. No cache
or uploaded artifact is created. Pin the source commit separately from the
workflow revision and retain both identities when recording a result.

The experiment validates its declared four-coordinate algebraic domain.
Passing does not validate a rounding law, complete fourth moment, native
hardware arithmetic, neural quality or energy saving. Hosted execution also
does not relax local WSL memory/disk guards.

The [first complete result](../reports/2026-12-11-support-algebra.md) retains
the actual producer report, independent replay output and all test evidence.
