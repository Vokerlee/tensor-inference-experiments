# Compatible Winograd filter preparation: immutable evidence

- [Native screen](compatible-filter-screen-20261206/report.json.gz):24 cached
  SANA decoder layers,1024 deterministic filter samples each, five controls.
  Scales cover all O/K256 weights; only distortion is sampled.
- [Independent complete audit](compatible-filter-audit-v2-20261206/report.json.gz):
  24576 filters,393216 exact rational transformed floors, feasible-mask spatial
  minima, all120 layer/control records and pooled statistics.
- The24 NPZ attachments retain sampled output/channel indices, codes and scales.
  Whole-group scale identities bind the unsampled range preparation.
- Process records retain all commands, source revisions, limits and logs.
  The first audit reproduced all layer results but failed pooled last-bit
  agreement because sequential addition differed from CPython3.12 compensated
  `sum`. Its incomplete report and failed process state are preserved. The
  corrected audit passes without relaxing any comparison.

Native source6a9f42f2 and final audit62e6f945 were clean/public during execution.
Twelve affected unit tests were exercised across development; the final added
regression uses exact rational accumulation to check pooled small contributions.
CPU jobs used two cores,1800MiB maximum memory and no swap/GPU/downloads.
Peak native RSS751404KiB is a host resource measurement.

Attachments are immutable hardlinks and content-deduplicated. No checkpoint,
full generated output or second model copy is archived. Integrity verification
does not establish scientific novelty, task quality or target hardware energy.

This is a weight-only impulse-operator screen, not inference on the captured
activations. The sample-pooled error is neither execution-weighted network error
nor an estimate of final image quality. Exact operator compatibility assumes the
declared integer/scaling contract; no physical accumulator or schedule is proven.
