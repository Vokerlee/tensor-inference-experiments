# Spatial lattice preparation and exact fixed-scale bounds

- [Native comparison](spatial-lattice-screen-20261206/report.json.gz):exactly the
  old24576 sampled kernels/24 layers, old complete-group steps and fallback codes.
  Preserve every new spatial/transformed code and per-filter old/new SSE.
- [Independent rational audit](spatial-lattice-audit-20261206/report.json.gz):
  Python integer/rational coset minima, all compatibility/range checks, exact
  no-worse comparison and per-filter distance to the unbounded lower bound.
- All48 small NPZ files and successful clean-source bounded process records
  are retained. The checker imports neither quantizer nor decoder. Shared
  capture/hash helpers are explicit. Source53320c44/cecdc182 is recorded.

24575/24576 candidate filters attain the exact unbounded fixed-scale minimum
while satisfying the transformed INT8 box. They therefore also attain the
bounded minimum individually. The remaining aggregate gap is tiny. This does
not optimize scales, prove inference quality or establish hardware energy.

All attachments are immutable hardlinks and content-deduplicated. No checkpoint
or full generated output is duplicated. Native/error statistics and exact
arithmetic certificates are separate from archive-integrity verification.
