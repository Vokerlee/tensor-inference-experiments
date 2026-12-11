# Finite support algebra passes independent hosted replay

The producer completes all 50,625 prespecified cases, and a separate integer-
vertex auditor reconstructs its actual report. All 22 analytical-anchor and
corruption-rejection tests pass. This validates the declared algebraic component;
it does not establish a useful neural precision controller.

## Domain and observed result

The domain consists of four coefficients chosen from `{0, 1, 4}` and four
variances chosen from `{0, 1/4, 1/2, 3/4, 1}`. For each case, the producer
compares the actual weighted variance sum, continuous box/simplex support,
sparse ranks `{0, 1, 4}` and the maximum-coefficient baseline. The sparse bound
is strictly below that baseline in 31,900 cases. This count describes bound
tightening on the finite domain, not improved model accuracy or admissions.

The independent auditor uses vertex enumeration in integer quarter-units,
without importing the producer, support module, NumPy or model code. It
matches all gap histograms, first maximum-gap witnesses and the ordered
per-case digest:

```text
e4039f635e4007d514bd3b396a10b87a54938d2208aa85b04665b8d074a10f35
```

The four hand-derived anchors are independent of replay-generated expected
answers. Mutation tests reject changed counts, histograms, witnesses, digest,
quantity declarations, typed schema values and source snapshots. Missing
original Git ancestry is reported separately from snapshot-hash checks.

The classical support construction is background, not a new theorem; see
[Bertsimas and Sim, The Price of Robustness](https://www.mit.edu/~dbertsim/papers/Robust%20Optimization/The%20price%20of%20Robustness.pdf).
Fourth-named output fields are squared-coefficient linear proxies. No complete
fourth moment, stochastic-rounding law or target-hardware arithmetic is tested.

## Execution, evidence and replay

The [successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48773599428)
uses source `c2f20a5aeda2e534980efca8a632d6d28635e772`, preserved by immutable
`snapshot/support-algebra-2026-12-11`. Source hashes match the intended support
scripts and tests. The numerical stages' peak resident sizes are 40,420 KiB for
the producer, 20,876 KiB for the auditor and 37,456 KiB for tests, under 512 MiB
address-space limits. These are hosted Python resources, not accelerator costs.
No models, CUDA builds or local numerical execution were involved.

The [complete evidence capsule](statistics/2026-12-11-support-algebra/README.md)
preserves the report, audit output, job log, source/runner identities and payload
hashes. The [workflow](../docs/support-algebra-ci.md) reads NumPy's pin from this
repository and pytest's pins from the engine at the recorded gitlink; no engine
requirements are duplicated and no Torch/CUDA environment is installed.

To repeat the hosted run after the workflow is on master:

```sh
gh workflow run support-algebra.yml --ref master \
    -f source_revision=c2f20a5aeda2e534980efca8a632d6d28635e772
```

The retained result concerns linear support envelopes only. The useful
admission rate on trained receivers, complete quality, observation/metadata
cost and target energy remain separate questions. Neither this finite pass nor
a lower algebraic envelope answers those questions.
