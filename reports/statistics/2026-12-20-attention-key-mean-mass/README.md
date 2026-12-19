# A lower mass estimate from prepared key means

## Frozen protocol

The [mass controls](../2026-12-20-attention-mass-oracles/README.md)
quantified the value of an early lower bound on total mass. Check a
specific signal for this opportunity. For a suffix group of size (n),
prepared mean key (mu_K), query (q) and fixed logit reference (m),
convexity gives
[
    sum_{i=1}^{n} exp(q^mathsf{T}k_i/sqrt d-m)
    ge nexp(q^mathsf{T}mu_K/sqrt d-m).
]
Using precomputed key means would require one scalar dot product per
future group and an exponential rounded down. It does not need the
unseen query/key products. Evaluate the strength of the ideal signal
on the stored 48 probability rows, where its exact counterpart is
the geometric mean of the corresponding represented probabilities.
This procedure does not reconstruct native logits. The decoded
samples contain no prepared keys or key-availability timestamps.

Freeze three realizable group menus for a hypothetical implementation:
one suffix mean, a suffix split at existing K256 boundaries, and a
single suffix mean with a one-bit downward loss in predicted weight.
For comparison retain the known-mass and accumulated-mass controls.
The grouped partition is fixed before evaluating the data. Use the
archived K64 U4 weights, value summaries and signed error enclosure.
Audit every resulting mass enclosure in the original integer lattice.
Compute both the causal greedy selection under the given covariate and
the constrained optimal selection. Report the algebraic approximation,
observation cost and available algorithmic opportunity separately.

Use the exact minimum unseen represented weight as a favorable
minimum-based control. A physical implementation based only on key
norms could yield a weaker floor. Include a same-mean counterexample
with different dispersion to check that a mean signal cannot estimate
the full mass exactly. Treat any improvement as conditional on
preparing the necessary key summary in time and paying for reading it.
