# Progressive Winograd product-reuse evidence

See the [mechanism, results and decision](../../2026-12-09-winograd-product-refinement.md).

`evidence.zip`: 434,061 bytes, 32 members; SHA-256
`5340fcb343f96632da7c2e992b95ce45eda52c545bfdc8c530ea712b25d9df71`.
It preserves both complete result versions, the successful ordered-graph
numerical audit, two failed audit histories, the exact rounding witness,
executed source versions and eight resource receipts/logs. Original models,
weights and captured tensors are referenced rather than duplicated.

From the experiment repository root:

```sh
python3 reports/statistics/2026-12-09-winograd-product-refinement/audit.py
```

This standard-library audit verifies every member hash, 96 exact rational
convolution coefficient equations, common-coordinate input relations, the
quantized counterexample, the rational rounding witness and all oracle cost
ledgers, including K128/N128 issue counts. It does not rerun neural products.

`scripts/audit_winograd_product_refinement.py` independently reruns those
products, quantizers and additive output corrections using existing owned
inputs/weights. Its preserved receipt covers all 48 operators and 9216
region-error records. To rerun it, extract `data/ordered.json` as `report.json`
in a temporary result directory and pass that directory with `--evidence`.
Original hash-bound capture/checkpoint prerequisites must already be present;
no weight restoration or downloading occurs.

The initial source used optimized separable FP64 contractions, while its
auditor used a reassociated flattened contraction. Their quantized results
are not the same numerical contract. Both failures are retained; they are
not counted as passes. The second version explicitly fixes the ordered
first-axis/second-axis transform graph. The SSE comparison tolerance was
unchanged. All jobs used 3 GiB maximum, no swap, two CPUs and a live Windows
free-space floor of 4 GiB; no OOM or high/max memory event was recorded.
