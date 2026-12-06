# A complete model now uses the shared integer-query frontend

The shared frontend reproduces all60000 logits and every legacy per-layer
counter of the [direct-format pilot](2026-12-06-lattice-format-selection.md).
This closes the gap between the earlier [frozen-source query test](2026-12-06-quarter-lattice-queries.md)
and actual complete-model execution. It does not establish hardware energy
savings or extend the ten-input equivalence result into a new200-input run.

## What runs

For each current K256 source group, the implementation independently observes
its raw range, chooses the same binary base, decodes FP32 bits once into the
bounded quarter-grid carrier and evaluates both integer candidates and the
fine reference. G32 maxima, factor decisions and format-selection scores use
integer operations. Existing mode and layout rules are reused unchanged.
The shared route never calls the direct FP4 source encoder; a regression test
forbids that hidden fallback. Native and three fixed controls retain their
original paths. No offline activation calibration or label tuning is added.

Both MLP projections change in36 layers of ConvNeXtV2, covering93.40745% of
mathematical MACs. The same ten exploratory inputs, checkpoint, static W8
quantization, native repeat and model preprocessing are retained. The complete
model executes real integer receiving products and subsequent original model
operations. Source input remains FP32 here; the earlier exhaustive BF16 codec
tests do not turn this into a full BF16-network trajectory experiment.

| Case | Logit relative L2 | Correct / native agreement | Proposed selected-source B |
|---|---:|---:|---:|
| Native | 0 | 7 /10 | — |
| POT5 | 0.298636 | 7 /10 | 56807478 |
| Linear5 | 0.192832 | 7 /10 | 59473538 |
| Fixed integer FP4 | 0.173909 | 7 /9 | 56427420 |
| Shared proxy | 0.172259 | 7 /10 | 57456918 |
| Shared conservative certificate | 0.179676 | 7 /10 | 57587893 |

These are identical to the earlier pilot, not independent new samples. The
proxy improves one output-error metric slightly but costs more source bytes
than fixed FP4. The conservative source-local guarantee still does not select
the smallest full-network output error.

## Work and storage that remain

Each hybrid performs107251200 valid-source bit decodes,214502400 integer
candidate queries and107251200 fine-reference queries. The legacy encoder
visit count321753600 is retained for compatibility and counts produced queries;
it does not mean three physical FP32 normalizations or three SRAM reads.
Existing integer score/reduction work remains and is audited separately.

A physically packed10-bit carrier would contain134064000B over the whole run;
actual padded INT16 reference containers contain276218880B. These accumulated
inventories do not determine peak storage, port traffic or target cycles.
Keeping two candidate streams, instead of a carrier, is another design point.
The original range must be available before selecting the binary base, and
other vector-unit consumers may still require original BF16 data.

The full128-value/cycle source path would need sufficient lanes for the bit
decoder, G32 range/factor logic, two integer candidate queries and score
reduction, with actual pipeline registers, buffering and ports. A small decode
table does not imply free many-port service. All candidate outputs still use
the same proposed ordinary INT8 K256 receiving geometry; a four-bit stored
code alone does not double physical MAC throughput again.

## Evidence boundary

The [compact capsule](statistics/2026-12-06-shared-lattice-vision/README.md)
preserves all counters/logits, execution log, parent-match record and artifact
audit. The independent audit reconstructs28016640 static W8 codes, checks1800
selected calls and all hashes/output metrics/geometry counters; it does not
independently replay every hidden activation. The current focused affected
suite passes81 tests. Established round-to-odd arithmetic is credited in the
[query report](2026-12-06-quarter-lattice-queries.md), not claimed as a new mode.

The component is numerically usable. It still needs a charged source/receiver
schedule and a favorable quality-versus-total-cost comparison before adoption
as an energy optimization. Host CPU duration is not accelerator timing.
