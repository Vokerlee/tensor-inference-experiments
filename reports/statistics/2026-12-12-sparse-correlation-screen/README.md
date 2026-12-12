# Exact sparse-observer class screen

`evidence.zip` contains the complete report and independent audit. All twenty
case aliases and ten distinct stored 128x128 forms are retained, with every
row's diagonal, absolute sum, sorted-edge prefix and all degree decisions.
Original Grams remain referenced in the immutable parent capsule instead of
being duplicated. The constructed dense K256/N128 BF16 witness is included.

- [Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48943470965), job150533685617, source `75ff55f197d6623758bfd1a6149d43fe90465994`: first attempt successful, four tests and independent exact replay.
- `manifest.json`: exact source, parent and complete capsule/member hashes.
- `hosted-log.json.gz`: lossless capsule-deduplicated log. Restore byte for byte with `scripts/research_log_archive.py restore` and this capsule.
- Parent: `../2026-12-10-receiver-witness/evidence.zip`, SHA `43f7913471f607b77e805f56d5cd95dd26fa39e070ef0503168da7646b6571e4`.

The parent's matrices are OUTPUT Grams. Here they define stored quadratic
forms / adjoint-domain geometry, not new original-forward inference errors.
The symmetric part of the stored binary64 data is analyzed exactly; this
does not validate their correspondence to an exact physical Gram. Every
degree is not excluded by the first sufficient dominance test. That is an
inconclusive result, not achieved coverage or evidence of useful hardware.
No models, weights, activations, random draws or target-energy measurements
were generated. Full limitations are in the linked human report.
