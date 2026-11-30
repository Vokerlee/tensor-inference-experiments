# Shared source before an upsampling block's readers

`sana_shared_source_pilot.py` tests a source representation before the internal
convolution/shortcut split. G32 INT4/INT8 POT quantization is performed once
per original spatial position. Both readers receive the same reconstructed
tensor. This differs from quantizing only a convolution's input while its
shortcut continues to use the original values.

The runner preserves native convolution weights and arithmetic. It isolates
source error; it does not claim to execute lower-bit MACs or packed SRAM reads.
Actual output arrays, per-input metrics and per-block source statistics are
saved after each image. A whole series is complete only after every requested
case finishes. Source formats and other readers outside the chosen block are
separate implementation questions.

The selected blocks come from the existing nearest2 adapter. The report names
every changed block; this scope must not be pooled with experiments changing
all eligible decoder convolutions. Captured references must replay exactly
before approximation results are accepted. A VAE-only checkpoint request avoids
downloading unrelated model components.
