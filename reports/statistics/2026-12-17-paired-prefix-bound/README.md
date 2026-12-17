# A guarded narrow issue after useful wide work

This replay follows the [signed receiver study](../2026-12-17-parametric-receiver-admission).
It tests a pre-issue certificate for the diagnostic receiver
\(y_0+t y_1\). The sources are pairs of rows from the learned ConvNeXt V2
768-to-128 projection used in the [scale study](../2026-12-17-learned-gemm-causal-scales).
The reference in this replay keeps the same decoded weights as the
candidate. The error under study comes from activation packing.
The physical model compares two K128 wide issues with one K256
narrow issue for a 256-channel block. These are modeled issue
capacities. The captured projection itself did not execute on that
hardware.

## Why the first guard failed

The ordinary paired policy tries to use narrow tails for both rows.
The two useful wide prefixes determine an anchor, and scalar spectral
bounds times signed source Grams bound the remaining reference
contribution and the error. A sufficient condition for relative
tolerance \(1/k\) is
\(\sqrt{A(t)}\ge\sqrt{B(t)}+k\sqrt{E(t)}\), with \(A\) the squared
anchor norm, \(B\) an upper bound on the remaining reference norm
squared, and \(E\) the error bound. The replay verifies this condition
over an interval by exact quadratic and quartic tests.

With two wide K256 blocks per row, all 48 pair cases actually meet
1/32 over \([-1,1]\). The paired useful-prefix certificate admits
zero. Even using the true reference norm, an offline tightened
spectral upper bound admits only two. An optimistic lower bound on
the best possible spectral factor admits at most five. Thus at
least 43 pairs still fail this class of source-Gram-only certificate
even with a true reference norm and a favorable spectral constant.
The certificate is designed to cover every residual orientation
consistent with its observation. A top right singular direction
can occur at any fixed coefficient while preserving that Gram.
The argument treats the orientation as otherwise unrestricted.

The replay also tries offline dyadic metrics derived from individual
decoded weight columns or groups of sixteen columns. With the true
reference and the full coefficient interval, they admit respectively
one and two pairs at 1/32 in the same profile. Neither yields a
useful-prefix admission there. The captured alternatives therefore
establish a difference between the exact error and the ability to
bound it from these inexpensive observations.

## Use the first wide tail as decision time

Execute the first row's last block wide. The second row's error then
contributes only as \(tWr_1\), where \(W\) is the common decoded
weight slice and \(r_1\) is the second row's packing residual.
The reference bound still uses the two earlier wide prefixes.
The guard may use the time during which the first wide tail runs.
If it misses the start of the second wide tail, the original wide
issues proceed at their reserved times in this schedule.

For fixed \(\theta=1/d\), use the sufficient integer condition
\[
dA-(1+d)B-d(1+d)k^2E\ge0 .
\]
A sign bit selects either \([-1,0]\) or \([0,1]\). Reflect the negative
interval to the positive one for the quadratic test. A common shift
rounds each coefficient downward before testing. Since the powers
\(1,t,t^2\) are nonnegative on \([0,1]\), admission based on the
rounded coefficients implies admission before the shift. The
tested final guard uses a signed 30-bit coefficient payload and
vertex products that fit in 64 bits. Earlier statistics and
coefficient formation still have their own width requirements.
The replay pays a modeled guard latency and one tick for delivering
the sign after prefix completion.

For the positive coefficient interval at four ticks per matrix
issue, an observer rate of 128 products/tick, guard evaluation in
four ticks, and without the artificial issue-window extension,
the tested fixed \(d=4\) guard gives the following results.

| Relative tolerance | Successful switches / 48 pair cases | Split-bank completion | Shared-bank completion |
| --- | ---: | ---: | ---: |
| 1/16 | 48 | 50 to 46 | 59 to 55 |
| 1/32 | 48 | 50 to 46 | 59 to 55 |
| 1/64 | 35 | 50 to 46 | 59 to 55 |
| 1/128 | 2 | 50 to 46 | 59 to 55 |

Each switched pair avoids one matrix issue. At 1/64 the other
13 pairs retain the wide finish. The observer performs 1,408
products per pair, comprising 768 for the two raw tails' signed
Gram, 384 for the anchor Gram and 256 for the second packed
tail's residual energy. One older BF16 tail is retained for pairing.
The 48 cases reuse the same 48 captured rows across adjacent-row
and half-offset pairing patterns. For this guard and service setup,
the negative coefficient interval produces no admissions.
With one tick per matrix issue and the unextended schedule, none
of the paid guard configurations accelerates completion.
Four-tick results are therefore conditional on overlap and the
declared resources. The observer and speculative packing have
modeled service and staging costs. No silicon latency, energy or
end-to-end accuracy result follows from these controls.

## Convolution transfer

Exact implicit im2col and exact Winograd F(2,3) implement a common
linear map. In 96 constructed paired cases with integer sources
and kernels, rounding the raw source before either lowering
preserves the output and the same signed Gram certificate.
Rounding the Winograd input transform instead changes the output
error Gram in all 96 cases. Across the three tested budgets, the
two placements give different verdicts in 55 of 288 decisions.
The controls identify why the location of rounding belongs in
the interface contract. They do not measure a learned convolution
or assume either lowering's finite hardware arithmetic is exact.

## Reproduction

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49971990437)
at `snapshot/paired-prefix-bound-v12-20261217` verified 1,115 prefix
controls, four spectral controls, 731 fixed-guard and 2,189
coefficient-reduction controls. It includes 144 learned source-pair
cases across the three prefix choices, 72 service profiles and the
constructed convolution checks. The manifest binds 35 source and
input blobs. It retains all 12 hosted logs, including three early
failures corrected in later snapshots. The nine successful
replays agree on the outputs they share.
