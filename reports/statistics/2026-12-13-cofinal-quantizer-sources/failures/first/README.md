# First frozen attempt retained

Source `ead7a643fa9b52fc535c68e9f25546bcbaaf8559`, tag
`research/cofinal-source-20261213`;
[run 49097994201](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49097994201),
job 151029339083. Eight tests and the producer passed; the independent auditor
failed on its query-type binding for the zero-source interval.

The auditor used integer `s=1`, whose Python division generated floating-point
budget strings instead of canonical rational strings. The sole correction in
`8b52fb582` uses `s=F(1)`. Candidate, producer, domains, thresholds and budgets
are unchanged. All five numerical input/output tables are byte-identical in the
successful v2 capsule. The complete six-file capsule and full hosted log are
preserved here; absence of oracle/audit files records the actual failure point.
No original tag or evidence was replaced. Local handling checked bytes/metadata,
without numerical replay.
