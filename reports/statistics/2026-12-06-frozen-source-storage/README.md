# Frozen source storage eligibility

The [complete report](frozen-source-storage-20261206/report.json.gz) checks all48
hash-bound SANA source arrays directly, without loading model weights. All
10063872 FP32-stored values have zero low16 bits, including all79488 producer128
cells. BF16 preserves these values exactly. Saved-patch logical bytes are
40255488 in FP32 or20127744 in BF16. These are overlapping sampled patches,
not unique full-image pixels, hardware transactions or full-model residency.

The successful clean/public sourceb493af90 process state/log and exponent
histograms are retained. Peak host RSS95208KiB. No new activations/model copy
or approximate BF16 quality experiment is created. Attachments are hardlinked.
