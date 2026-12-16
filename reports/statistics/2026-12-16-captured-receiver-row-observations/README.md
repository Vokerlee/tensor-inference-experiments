# Paid row observations before a normalization receiver

The frozen [hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49686240671) independently audited 96 earlier low-bit cases from one ConvNeXtV2 image, twelve spatial rows, and three reconstructed weight banks. The imposed receiver is L2 normalization with a (2^{-16}) clamp. The selected rows depend on the fixed weights alone. Each probe acquires one exact scalar product of an original activation vector with a selected weight row. A conditional output-Gram certificate combines those observations with unweighted source moments and the emitted low-bit product. Unqueried reference output components are used only for the offline audit.

| Exact probes | Clamp proved | Certified at cosine 4/5 | Logical probe products per case |
|---:|---:|---:|---:|
| 0 | 67 | 0 | 0 |
| 1 | 95 | 0 | 384 |
| 4 | 96 | 1 | 1536 |
| 8 | 96 | 4 | 3072 |
| 16 | 96 | 8 | 6144 |
| 32 | 96 | 21 | 12288 |

All 96 exact labels pass at cosine 4/5. At cosines 399/401, 143/145, and 63/65 the exact labels pass 2, 26, and 60 cases. The guard certifies zero cases at those stricter thresholds for every tested prefix. A guard failure leaves the case unresolved.

One exact probe distinguishes every stored adverse permutation at each tested threshold. For the 26 permutations at 143/145, nearest-even bins of width 1/16 distinguish 25 with one probe and 26 with four. At 4/5 one exact or binned probe distinguishes all 32 saved permutations. The binned scalar is a separation diagnostic. The certificate uses exact observations.

Thirty-two probes use one third of the 36,864 logical products of a dense exact reference, in addition to the low-bit path. The probe also needs the prepared Gram and projection service. The two output centers have 5088 component updates at 32 observations. The byte ledger for FP32 receipts assumes representability. Full finite execution, selected-lane scheduling, model accuracy and device energy remain unevaluated.

The independent auditor checks all cases and rejects four corrupted controls. The first run failed before computing cases because it looked for a separate clamp field. In the second run, the control-label key failed during audit report serialization. Its three producer members are byte-identical to the successful run. Both failure logs are preserved with the verified capsule, log, source digests and case summaries in the [index](index.json).
