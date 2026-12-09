# Exact ordered prefixes: complete tie-mask evidence

The archive retains all 52,488 toy cases and every prefix, both complete input
cohorts, every native output and admission mask, raw timing rounds, source
snapshots, compilation output and guarded resource logs. Compiled executables
are reproducible build products and are not duplicated in the archive.

From the experiments repository using the existing pinned environment:

```sh
.venv/bin/python reports/statistics/2026-12-09-prefix-tie-mask/audit.py
```

The auditor imports the independent audit module, NumPy and the standard library.
It imports neither mathematical nor CUDA producers. It replays every toy prefix,
105,120 native output words, 21,024 diagnostic masks and all timing aggregates.
The 144 original frozen P/V trajectories are repeated at larger batch sizes;
these repetitions are not independent neural observations. The constructed
tie-rich cohort is a favorable mechanism control, not a measured model workload.

Mathematical regeneration needs only the pinned Python dependencies:

```sh
.venv/bin/python scripts/probe_prefix_tie_mask.py --output results/prefix-tie-replay
```

For GPU replay, extract `gpu/original-input.txt` from `evidence.zip`, then run
`scripts/benchmark_prefix_tie.py --input PATH --output results/prefix-tie-gpu-replay`
with a fresh result directory. This uses the existing CUDA12.8 toolchain and
SM89 GPU; it downloads nothing. The driver supplies both row-major and
column-major layouts. The initial driver rotated five methods; the current
driver adds a sixth control that pays for GPU transposition on every invocation.

Timings include candidate decoding, scan, masks, guards and exact fallback.
Product generation, input-layout conversion, graph setup and host transfers are
excluded equally. Results concern a host GPU simulation primitive; they do not
measure whole-GEMM speed, complete network simulation or target-device energy.

## Follow-up with paid layout conversion

`layout-evidence.zip` retains the additional complete run, all six methods,
raw timings, native outputs, sources and resource logs. `layout-manifest.json`
binds it to the unchanged input members in the original capsule; the inputs
are reused without duplication. Run the independent follow-up audit with:

```sh
.venv/bin/python reports/statistics/2026-12-09-prefix-tie-mask/audit_layout.py
```

This checks another 126,144 output words and 21,024 diagnostic masks and compares
the original-row input contract separately from the prepared-column lower bound.
