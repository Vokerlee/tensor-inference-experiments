# Rational Fourier crop evidence

`evidence.zip` retains both complete executed reports, their exact public source
snapshots and resource receipts. The first run tests Fourier/crop identities;
the second adds four valid-region guard comparisons. Their 2048 fixture records
are identical. This is a finite constructed diagnostic, not neural statistics.

From the experiments root, with the same resource limits:

```sh
python3 reports/statistics/2026-12-10-spectral-crop/audit.py
```

Only the standard library is needed. The auditor imports no producer. It derives
the direct two-tap convolution first, uses explicit four-point Fourier formulas,
reconstructs every retained-mask result and checks all 8192 decisions. All
quantities are exact rational numbers. Capsule/member hashes are verified.
`verification.json` preserves the replay receipt and its source hash.
It also retains an auxiliary report-receipt writing failure and its source;
the duplicate-keyword fix did not alter numerical checks or tolerances.

A full-transform relative metric is not a valid-region relative metric. The
corrected norm-envelope guard has no invalid admissions on this grid, but admits
no case with nonzero omitted full-output energy. That conservatism is retained,
not hidden by counting exact cases as useful approximate admissions.

No GPU, network, weight download, task-quality result, timing or energy estimate
is involved. Four-point exact arithmetic does not emulate finite FFT hardware.
