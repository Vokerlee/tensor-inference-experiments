# Complete recurrent-state budget evidence

`evidence.zip` preserves all four full JSON receipts: the initial ten-record
pilot, the tighter-tolerance twenty-record pilot, the diagonal twenty-four-
record extension, and the final twenty-four-record committed-source replay.
No rounding branch or unfavorable policy is omitted. Failed early test
expectations and the pilot/test logs and terminal resource states are included.

`manifest.json` identifies the canonical execution commit, members, sizes and
SHA-256 hashes. Records use exact rational strings; parse them with Python's
`fractions.Fraction`, without converting through floating point. The final
receipt is the canonical result; prior receipts agree in every pre-existing
numeric field with the corresponding final records.

From the repository root, with the existing pinned environment:

```sh
.venv/bin/python scripts/probe_recurrent_state_budget.py --output /tmp/recurrent-state-budgets.json
.venv/bin/python -m pytest -q tests/test_recurrent_state_budget.py
.venv/bin/python reports/statistics/2026-12-09-recurrent-state-budgets/audit.py
```

The probe and archive audit use only the standard library. The audit checks
every archived hash, branch probability, conditional centering/variance,
cross-coordinate covariance, finite code range, full pre-/post-write mean-square
error and guarantee admission. It also checks all earlier record fields against
the final receipt. It does not certify arbitrary transitions, finite-precision
hardware, learned model quality or energy. Original runs used the local
3 GiB memory/zero-swap/two-CPU guard and the Windows free-space guard.
