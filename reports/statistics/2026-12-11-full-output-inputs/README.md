# Existing source rows for complete-output controls

This capsule contains eight FP32 NPY row slices from earlier captures: two
ConvNeXt V2 fc2 cases with the exact 128 previously selected rows, and six
16-row SANA last-FFN cases across blocks 0, 14 and 27 and two steps. The byte
packager imports no array library. The manifest binds parent archive/report
identities, row indices, every member and the complete capsule. Baseline BF16
conversion and comparison with previously published source identities must
be checked by the hosted numerical diagnostic before any result is claimed.

Four complete weight tensors are specified by pinned revisions, complete
safetensors header identities and exact byte intervals. They are fetched only
on the transient hosted runner and are not in this capsule. Numerical replay
uses this small committed capsule; repacking additionally requires the original
parent captures at the recorded paths. No model inference was performed to
produce these inputs.
