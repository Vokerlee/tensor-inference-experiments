# Exact anchored threshold broadcast

The converter prepares a cutoff once for events with the same pivot count,
random word and overlap role. Each consumer compares its own live fractional
count with that cutoff. This realizes the minimum pair disagreement for
the stipulated pivot overlaps. Different marginal counts can use the
same cutoff.

The independent auditor reconstructed 87,040 cutoffs from their defining
prefix intervals and checked 1,445 marginal and overlap combinations.
The unequal-fraction example had 128 disagreements out of 1,024 words,
compared with 384 for the previous selector construction. Both preserve
the specified pivot overlaps. Three altered cutoff records were rejected.

[Successful run 49666693372](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49666693372)
used frozen source `10d5f320102b63980924d1bba7e9d82885d0c0fb`. The two
scientific steps also passed in the first run, which failed when an
incorrect shell hash command prevented evidence capture. The first log
is retained. The corrected workflow reran the same implementation,
independent auditor and protocol, with identical audit results.

The JSON index binds the ZIP and both complete logs. The ZIP contains the
full cutoff table and the two result records. No model or package was used.
The logical resource ledger counts preparations, leaf comparisons and
resident threshold bits. Reuse applies among consumers of one lane when
its pivot, role and word match. It does not imply free sharing between
lanes that need independent words. The audit measures neither device
time nor energy.
