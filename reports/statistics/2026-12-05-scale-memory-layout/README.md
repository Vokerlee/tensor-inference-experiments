# Live code/scale placement microcontract evidence

- [Native192 writer cases and2784 preloaded reader cases](scale-memory-layout-20261205/report.json.gz),
  source011e9806;192 compressed write witnesses and one complete read bundle.
- [Independent audit](scale-memory-layout-audit-v2-20261205/report.json.gz),
  source9ffb6f46:45949 write phases/1439880 writes and4621 read phases/357201 reads.
- Native, failed first audit and corrected audit commands/logs are retained.
  The first audit completed its checks but failed constructing the report due
  to a provenance-field collision. No native evidence was replaced.
- Parent: the already archived expanded finite-window-feeder geometry report;
  its hash is bound in the native report. No new source tensors or model files.

Write witnesses include arrivals, backpressure, finite ingress, one pending
scale, physical word locations and completions. All cold/cached-scale source
pairs, including odd final cells, remain in the compressed read bundle. Archive
manifests deduplicate identical witnesses and preserve every logical reference.
Attachments are hardlinked from completed immutable runs rather than copied.

These are separate write and already-committed read experiments, not concurrent
single-port memory or a full producer/matrix/output schedule. The proposed cell
contains128 channel-contiguous INT8 values and a16-bit scale, with128 banks of
16-bit words. Its producer order is not confirmed target hardware. Fixed swizzle
alignment and tail reservation are charged. Quantizer/routing/cache delivery,
scale prefetch, numerical quality and target timing/energy are not measured.
Peak RSS is98716KiB native and102744KiB for the completed audit; host cost only.
