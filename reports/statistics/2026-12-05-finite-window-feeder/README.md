# Finite spatial feeder evidence

Three compressed reports retain the original180 cases, expanded288 cases and
independent audit of the expanded campaign. The180 previous cases were
re-executed with identical summaries and compressed witness hashes.

- [Original campaign](finite-window-feeder-20261205/report.json.gz):132 feasible,
  48 capacity rejections; clean source9f73d67f.
- [Expanded order controls](finite-window-feeder-v2-20261205/report.json.gz):228
  feasible,60 capacity rejections; clean source613068bf.
- [Independent audit](finite-window-feeder-audit-20261205/report.json.gz):94269
  phases,5016130 source-word reads and3302856 writes checked; source613068bf.
- Terminal commands and logs are included with each run. RSS peaks are60648,
  65148 and80260KiB respectively; these are host resource measurements only.

The manifests bind every original logical witness reference; identical files
share an archive target. There are366 supplementary references mapped to186
unique attachments, plus three compressed reports. No source tensors or model
checkpoints are copied here. Verify contents with `scripts/verify_evidence_git.py`.

The proposed format stores128 channels of one source pixel per cell; it is not
confirmed target hardware ordering. Recorded SANA, SDXL, LTX and Wan shapes only
select channel counts128/512/1024 for hypothetical6x6 spatial cohorts. Video uses
one spatial slice, not temporal accumulation. The generic source SRAM has128
16-bit banks of1024 words each; no private target buffer capacity is inferred.

Witnesses establish source-word ownership, explicit bank-port legality and
finite queues/cache under the declared policy. Source cache delivery bandwidth,
quantization latency, transforms, weights, partial sums, inter-cohort overwrites,
whole-network quality and energy are outside the model. A sink consumes source
work items; service phases across different request types are not comparable
matrix timings. Capacity failure applies to the chosen collector, not an entire
convolution algorithm. A small cache is an experimental parameter, not a
hardware requirement.
