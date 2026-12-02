# Long hybrid temporal execution with source9 history

Preserves a complete161-frame128x128 Wan2.2 decoding campaign using the existing min7 hybrid temporal selector.1230 changed convolution calls and1148 encoded-history state ledgers are independently re-audited. Matrix products, source encoding and receiving explicitly use the own native engine; other graph operations retain their original implementations.

Pixel PSNR against the unchanged native decoder is 40.94243565dB. Persistent encoded history is 30,096,384bytes; the maximum observed encoded-plus-other-raw-cache boundary is 35,613,696bytes. This excludes current activations, workspaces, weights, outputs and unseen peaks. It is not complete working-set fit or physical traffic.

The matched source9 hybrid control reaches40.94243565dB. OrdinaryINT8 reaches40.94062860dB, a difference of about0.00181dB, while reducing persistent encoded bytes from30,096,384to26,786,816. OrdinaryINT8 versus source9 output PSNR is45.69772141dB. This is a limited numerical comparison, not a population/task-quality equivalence claim or measured hardware energy. Source9 preserves later scalar-rounding information; this stronger numerical contract does not automatically justify its storage premium.

Inputs are continuousvtestframes193–353 from the existing pinned video, resized/cropped to128x128. They are disjoint from the earlier short frame interval but not an independent dataset. Changed resolution/content prevents attributing a short-versus-long PSNR difference to temporal drift. The native finite temporal-support analysis is preserved separately; controller state can extend dependency beyond native paths.

The full output arrays and execution logs are archived with immutable sourcea6b33080, engine713b050 and exact library fingerprint. Archive restoration and re-audit pass. audit/frames.csv separates native-reference error from additional cache error; audit/cases.csv and owned-state.csv preserve aggregate and per-call geometry. The uncached first output frame must match source9. Source9 history geometry is checked without claiming a long raw-history implementation byte-identity control.

Reproduce the audited data with scripts/report_causal_sequence.py, the native reference2026-12-01-wan-long-vtest-native, the source9 hybrid archive2026-12-02-wan-long-vtest-hybrid-source9 and this mode's archive. CUDA duration is not target-chip cycles or energy; packed cache precision is not a claim about native matrix input precision.
