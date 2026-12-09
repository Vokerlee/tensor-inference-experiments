# Quantized-reference prefix pilot records

The [report](../../2026-12-09-quantized-reference-prefixes.md) states the exact
reference, observation contract, synthetic population and negative cost result.

- `results/` contains complete initial, bounded-contract and public receipts.
- `pilot-arrays.zip` retains all 45 original array containers across the three
  runs: inputs/candidate, code/scale outputs, prefixes, masks, queried reference
  values, accepted bounds, orders and sign vectors.
- `development-history.zip` retains both private prototypes, the original and
  fixed finite-count script, all 625 detailed count records, cancellation
  arrays, paid-cost analysis and complete logs including the first serialization
  failure. Historical sources retain their original paths.
- `evidence.json` binds all files/members, numeric replay equality and guarded
  resource records.
- `audit.py` independently reconstructs sequential FP32 targets, uses integer
  ratios for POT scales/nearest-even codes, checks repaired words and verifies
  public source blobs. `audit.json` records its explicit scope.

The clean public execution source is experiments commit
`7448550da86a62f34cea6876337b661b379991fc`. Use the existing pinned dependencies:

```sh
.venv/bin/python scripts/probe_quantized_reference_prefix.py --output <fresh-output>
.venv/bin/python -m pytest -q tests/test_quantized_reference_prefix.py
.venv/bin/python reports/statistics/2026-12-09-quantized-reference-prefixes/audit.py \
    --output <fresh-audit.json>
```

No input/model download is needed. The audit needs Git history for the recorded
source. Do not use Python's `-O` flag. New runs change timing/provenance receipts;
compare numeric arrays and non-timing statistics. The source-bound comparison
additionally assumes a valid candidate arithmetic bound, whereas the sketch
path checks an arbitrary candidate within its stated grid/shape contract.
Neither a finite test nor the provided Python PRNG establishes correctness for
all random draws: the mathematical statement assumes fresh independent uniform
signs and an independently valid reference error allowance.
