# Second response storage failure

Hosted run [49140467981](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49140467981), frozen source `4968fa9b0a0706ad7f397f987860c78fe3eb3c5d`, passed all eight contracts. Typed integer/instruction arrays reduced the producer directory to 9,967,777 bytes, still above the unchanged 8 MiB raw limit. The numerical auditor was skipped.

The full failure log is retained. Its numerical payload was not exported and is unavailable. This is a storage failure, not verified evidence of numerical accuracy or performance. The next storage-only revision shares repeated source rows and record schemas, and preserves oversized failed output separately without classifying it as a pass. Numerical cases, arithmetic and tolerances stay fixed.
