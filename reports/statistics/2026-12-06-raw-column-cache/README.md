# Window-local FP32 transform and final INT8 column cache

The [complete report](raw-column-cache-20261206/report.json.gz) checks all 48
frozen operator cases and 304 transformed columns. All 17891328 final INT8 codes
and their FP32 steps match the independently audited horizontal-first baseline.
No new products or neural outputs are measured; identical operands hand off to
that existing product/output evidence.

Source 44736ce8 was clean/public. A sequential bounded CPU process completed;
its log and state are immutable hardlinks. Maximum vector scratch is 4096 bytes;
maximum retained code-plus-scale cache on the sampled windows is 66560 bytes.
Host RSS 758652 KiB includes offline golden arrays, weights and input captures;
it is not the deployed workspace size or target cost.

Caller-owned source storage, scalar control, source packing, bank service,
weights and result lifetime remain separate. This proves a strong known raw
frontend arithmetic/storage control, not a complete hardware schedule.
