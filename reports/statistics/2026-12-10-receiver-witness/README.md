# Receiver-bound evidence and two replay levels

The capsule preserves the complete report and all 20 statistics attachments:
1888 reference norms, all three candidate error/residual norms per row,
Gram matrices, power-of-two exponents, selected indices and source identities.
Executed producer/auditor snapshots and guarded resource receipts are included.
Raw model weights and activation captures are not copied.

From the experiments root, under the usual resource limits:

```sh
python3 reports/statistics/2026-12-10-receiver-witness/audit.py
```

This NumPy-based portable auditor verifies member hashes, norm-bound preparation,
every saved-statistics decision and fixed-precision control. It does not
independently reconstruct raw matrix products from norms alone.

The separate `scripts/audit_receiver_witness.py` performs that stronger replay
with the original hash-bound inputs. It uses Torch BF16/FP64 and a different
scale-selection implementation, imports no producer, and reconstructs all
20 cases. Its successful receipt is retained. It requires the already-owned
inputs referenced by `receiver_witness_inputs.py`; the portable capsule is not
a replacement for those inputs. Quantities remain local-panel FP64 diagnostics,
not certified hardware arithmetic, whole-network quality or device energy.
