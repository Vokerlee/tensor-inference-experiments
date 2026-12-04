# Audited whole-network GRN precision comparisons

Nine complete JSON reports preserve two single-image smokes, a reused 20-image
pilot, a reused 100-image run, their independent whole-network audits and the
identity-aligned cohort summary. `index.json` binds compressed JSON payloads;
`evidence.json` binds 215 logical byte-exact attachments, including all traces,
logits/labels and eight run/audit logs. Identical immutable attachments share
one archive member. No checkpoint or duplicate captured inputs are included.
All numerical values and unfavorable outcomes are retained.

## Executed arithmetic

All eighteen installed ConvNeXtV2-Tiny GRN->fc2 pairs participate. Surrounding
operators remain native FP32. Every changed invocation collects statistics from
its own actual current input. Early POT8 source coding precedes the current gain.
Activation-side processing requantizes the gained source; weight-side processing
actually prepares/requantizes W8 times the current channel gain. The fixed beta
projection uses original reconstructed W8. Receiving products execute CPU
INT8/INT32 operations and ordered grouped FP32 rescaling. No rows are compacted
and no controller adds a GEMM.

BF16-retained post6/post8 preserve original pre-retention statistics, apply
ordered GRN after retention and quantize its output. Weights8 and paired-float
separate fixed weight error and the established affine gain-placement identity.
Shape-hybrid4 chooses early8-w iff M>=4*N; otherwise post8. This prespecified
shape-only scalar-work proxy uses neither labels nor offline activation ranges.
Its threshold is not a hardware optimum. Known live modulation is not new algebra.

Independent replay imports neither producer encoding/weight helpers nor its
Torch integer oracle. It reconstructs statistics, source/weight codes, scales,
integer products and full logits. Exact NumPy FP64 dots on K256 integer operands
are explicitly rescaled in FP32. All 12,600 modified receiver invocations in the
100 run replay exactly; the native model is byte-restored. The 20 images are
included within 100: all shared logits and 2,160 receiver records match. They are
not independent replication or a holdout.

## Reproduce

Report provenance records exact clean revisions and script hashes:100 source
8a46c098; 20 source cdae742f. Use the already cached pinned checkpoint,
preprocessing and input identities. No automatic download occurs. Original
smokes additionally bind native/transport and local gain/post parent reports
identified by their hashes; these are archived in the preceding GRN capsules.

```sh
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-05-grn-paired-inference
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-05-grn-paired-inference --restore /tmp/grn-paired-restored
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_grn_precision_vision.py --per-class 10 --sample-offset-per-class 10 --output results/grn-paired-rerun
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_grn_precision_vision.py --evidence results/grn-paired-rerun/report.json --output results/grn-paired-rerun-audit
```

Restore into a new directory; inspect there or copy only required artifacts into
matching `results/` paths. Never overwrite evidence. The probe with `--per-class 2`
recreates the pilot. The cohort-summary CLI binds both report/audit pairs using
`--smaller`, `--smaller-audit`, `--larger`, `--larger-audit` and a fresh `--output`.

## Limits and resource guards

Reused bounded ten-class images do not establish population accuracy or
generative quality. Retained-format counts exclude producer queues, concurrent
operands, scratch, original statistics, alignment, ports and physical transfers.
Lossless BF16 sizes count each actual trajectory; lossless-late hybrid is a
count-only alternative. No target latency, energy, area or whole-model memory
claim follows. Sequential CPU jobs used two cores, MemoryMax 1800/High 1500 MiB and
zero swap;100 probe/audit peak process RSS 1,177,120/1,124,612 KiB. RSS is a resource
guard, not an accelerator measurement. No new models or data were downloaded.
