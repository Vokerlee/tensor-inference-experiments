# Carry-domain precision and observation evidence

The capsule retains every one of the 120 domain records, all 432 precision/mode
alternatives, and complete reachable-sum masks for 20 independently enumerated
small domains. Both signed and smaller-exponent products remain in those sets.
It also retains all 512 native output words: one packed paired instruction and
the three default-path controls. Sources, exact launch registers, PTX and guarded
resource logs are hash-bound by `manifest.json`.

From the experiments repository, using the existing pinned environment:

```sh
.venv/bin/python reports/statistics/2026-12-09-carry-domain-observability/audit.py
```

The CPU auditor imports only the independent audit module, NumPy and the standard
library; it does not import the mathematical or GPU producers. It re-enumerates
every small-domain mask, checks all precision/mode alternatives and reconstructs
every native output from the actual packed register values.

To regenerate the mathematical records into a fresh output directory:

```sh
.venv/bin/python scripts/carry_domain_precision.py --output results/carry-domain-replay
.venv/bin/python scripts/audit_carry_domain_precision.py --report results/carry-domain-replay/report.json --output results/carry-domain-audit.json.gz
```

The original clean source revision is recorded in each dataset. Native replay
uses `scripts/probe_normalization_separator.py --pack-pair --output` with a fresh
directory under `results`; omit `--pack-pair` for the default controls. It requires
an installed compatible GPU/driver and the existing NVRTC dependency. Larger
fused groups are mathematical cases, not measurements on our target accelerator.

No model, weights or activation capture is needed. Two scalar observations were
packed into one MMA; the query lower bound is not an instruction lower bound.
No physical circuit identification, simulator speedup or chip-energy claim follows.
