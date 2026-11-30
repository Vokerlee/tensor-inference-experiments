# Four-input integer Winograd follow-up evidence

Two original JSON reports, complete referenced arrays/prepared-weight summaries
and both logs are preserved. Twelve logical attachments are byte-exact; the
unchanged original output is deduplicated. No model checkpoint is redistributed.

The first campaign was externally interrupted after original/post-transform
INT8/coarse spatial INT8 completed. Its JSON still says `running`; no process
remains. Partial progress on the subsequent fine-scale case had no complete
array and is not reported as a result. The resumed campaign completed fine
INT8 and INT4 on the same four previously captured inputs. Their unchanged
reference arrays match exactly. Source commits and script hashes remain in
both reports; do not pool these inputs as new independent samples.

Rebuild the independently checked comparison tables:

```sh
.venv/bin/python scripts/report_decoder_series.py \
    --archive reports/statistics/2026-11-30-winograd-integer-followup \
    --allow-incomplete winograd-input-20261130-followup \
    --output results/followup-tables
```

The auditor verifies all archive hashes, recalculates aggregate/per-input
metrics from raw and clipped outputs, checks the common unchanged reference
and preserves the interrupted status. Six containers, 24 per-input records
and 384 changed-layer calls were audited. Conditional transfer tables price
alternative materializations separately; they are not measured SRAM traffic.
