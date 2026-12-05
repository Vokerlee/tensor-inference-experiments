# Finite concurrent scale-packet reader evidence

- [Native192 finite-reader cases](scale-cohort-reader-20261205/report.json.gz):
  all2784 previous isolated pair reads re-executed unchanged before this campaign.
- [Independent audit](scale-cohort-reader-audit-20261205/report.json.gz):13285
  phases and1428804 read words, including ordered retirement, finite slot
  admission, word ownership, capacities and complete case coverage.
- Public clean source29b4fbb0;51 affected tests pass. Peak RSS100688KiB native,
  41896KiB audit. Commands and terminal logs are retained with each run.

Every compressed witness is preserved; attachments are hardlinked from immutable
completed runs and content-deduplicated. Parent code/scale evidence is separately
archived and hash-bound. There are no new model weights or activation tensors.

The reader consumes an already committed cohort, with1/2/4/8 packet slots and
130 16-bit words reserved per slot (260 bytes). Cold cases include all scales;
cached-scale cases have an unpaid external metadata precondition. Independent
bank addressing, arbitrary routing/reassembly and one descriptor retirement per
phase are declared abstractions. Producer/writer concurrency, matrix execution,
routing circuitry, quantizer costs, final quality and target timing/energy are
not established. The small buffer is a stronger known baseline, not a new PhD
algorithm or an actual accelerator speedup.

Packets scan source cells once, not actual im2col/Winograd window requests.
Window overlap/reuse, range alignment and coefficient production are outside
this diagnostic; equal service here does not establish equal convolution rates.
