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

## Results

All observed lower bounds and every selected final product passed
the integer-lattice verification. The observed geometric means test
the quality of the proposed summary on the represented probabilities.
Prepared means, live QK rounding, and the arrival of future keys are
additional conditions for an implementable bound.

| Prior information | Optimal narrow positions | Causal greedy positions |
|---|---:|---:|
| Accumulated mass | 22,192 | 22,064 |
| Favorable exact minimum of remaining weights | 22,192 | 22,064 |
| One suffix mean | 22,896 | 21,552 |
| One suffix mean, predicted mass cut in half | 22,512 | 22,128 |
| Grouped suffix means | 23,280 | 21,552 |
| Half of the true row mass promised | 23,856 | 23,344 |
| Exact full mass | 24,555 | 22,369 |

Grouping recovers 1,088 of the 2,363-position full-information
gap for the exact policy search. The exhibited greedy policy loses
512 positions with either full-strength mean signal. It is tempted
to spend a larger budget on early blocks, so a valid lower mass
bound can worsen the greedy plan. Halving the bound changes those
choices and gains 64 positions, which still supplies weak evidence
for adding an observer. The exact minimum control gains nothing.
The one-mean promise is zero at the first boundary in 16 of 48 rows
because the represented tail contains zero.

An analogous 64-dimensional query/key interface would require at
most 16 extra dot products per query for the one-mean test.
Counting all evaluations without reusing repeated group values gives
30,720 multiply-adds for the suffix means and 90,624 for grouped
means across these rows, versus 1,981,440 for a full QK product at
that dimension. These are geometry counts, not a measured cost.
Caching repeated group signals avoids some grouped recomputation,
but then needs state and early access. At most sixteen length-64
FP32 suffix means occupy 4 KiB per head at the highest resolution.
The lower bound also needs scale and exponential rounding
allowances. No codec or observer benefit in accelerator ticks has
been established. Before paying those costs, a selection method
must realize part of the mathematical opportunity without consuming
the buffer or the protected fallback deadline.

## Reproduction

Run `python3 scripts/compare_attention_key_mean_mass.py` from the repository root.
[result.json](result.json) contains the audited lower masses and
per-row schedules' scores.
[Hosted run 50541021880](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50541021880)
uses [source 89de7eb6](https://github.com/Vokerlee/tensor-inference-experiments/tree/89de7eb6904b9e166b4c5b0a37c64fc0590d36ee).
