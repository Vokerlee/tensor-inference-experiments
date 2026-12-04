# Local spatial precision: complete model controls and audits

Seven complete reports preserve a native224 receiver capture, two20-image
pilot campaigns, a disjoint100-image campaign, matched POT100 controls, and
both the original and final independent artifact audits. All logits, labels,
per-call row modes, source-budget traces, prepared weight arrays, progress
records and execution logs are retained. The47 logical attachments deduplicate
identical containers; immutable raw/capsule files share local inodes.

See the [interpretation and conditional traffic comparison](../../2026-12-04-spatial-precision.md).
No target hardware energy or latency is measured.

## Executed sources and input scope

| Campaign | Clean executed source | Inputs |
|---|---|---|
| `spatial-native224-20261204` | `7c38c440e5476ba7362e03d7cb8511f22360d856` | One existing160px image, native configured224 preprocessing |
| `spatial-vision20-20261204` | `67d1dcdb003426895ea1c9c755be2aec1dd1528a` | Two/class, offset10/class |
| `spatial-energy20-20261204` | `810164fe6fe80cdc4ceaf768708b11e637b76156` | The same20 images |
| `spatial-vision100-20261204` | `8c20e1f670dfdcc5a5a296ebed755e1da7b231ee` | Ten/class, offset30/class; disjoint from the20 pilots |
| `spatial-pot100-20261204` | `55e9cbda12e91c2b67d0ecffd04281b024d38134` | The same100 images |
| `spatial-vision-audit-20261204` | `9526b535a7d08ba2d0c1b2768954c615277253c4` | Original three model campaigns |
| `spatial-vision-audit-v2-20261204` | `55e9cbda12e91c2b67d0ecffd04281b024d38134` | All four model campaigns |

The earlier audit executed a clean local commit before its code PR was amended.
Its exact three source files are archived under that campaign's `source/`, with
hashes checked against its report. The final audit runs from public source and
supersedes its conclusions; the earlier evidence remains unchanged.

Checkpoint: `timm/convnextv2_tiny.fcmae_ft_in22k_in1k` revision
`b1dd46230e80bf4cc3fa0c3c905db2c3ec53a817`; its model/config hashes and all input
paths/hashes/preprocessing are in every model report. The input data are cached
Imagenette2-160 validation images, transformed to224px, evaluated with the
original1000-class head. These subsets are not ImageNet population evaluation.
No checkpoint, dataset, or private prototype is bundled as published evidence.
Checkpoints and images can be acquired again at the pinned versions.

## Restore and reproduce

Restore the capsule to a fresh directory, then place the restored `results/`
tree in the experiment checkout without overwriting existing evidence:

```sh
.venv/bin/python scripts/archive_selective_reference_evidence.py --output reports/statistics/2026-12-04-spatial-precision --restore /tmp/spatial-restored
.venv/bin/python scripts/verify_evidence_git.py --revision HEAD --prefix reports/statistics/2026-12-04-spatial-precision
```

The restore command checks compressed JSON and every attachment before restoring
logical aliases. The Git verifier checks committed blobs, including ignored
logs, rather than accepting files that happen to exist on disk.

With the required cached inputs and dependencies, use unused output paths:

```sh
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 2 --sample-offset-per-class 10 --size 4 --cases native weights8 basis-raw pot8 linear8 linear6 fixed84-linear auto-t4 auto-t3 auto-t2 --output results/spatial-vision20-replay
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 2 --sample-offset-per-class 10 --size 4 --cases native energy-t8 energy-t6 energy-t4 --output results/spatial-energy20-replay
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --size 4 --cases native weights8 linear8 linear6 linear4 basis8-pot fixed84-linear energy-t8 energy-t6 energy-t4 identity-energy-t6 identity-energy-t4 --output results/spatial-vision100-replay
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/probe_spatial_precision_vision.py --per-class 10 --sample-offset-per-class 30 --size 4 --cases native pot8 pot6 pot4 --output results/spatial-pot100-replay
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/audit_spatial_precision_vision.py --campaign results/spatial-vision20-replay results/spatial-energy20-replay results/spatial-vision100-replay results/spatial-pot100-replay --output results/spatial-vision-audit-replay
```

For version-exact historical reports, use the corresponding source above. Newer
sources add a compatible scale-byte counter and less frequent report snapshots;
the scientific arrays remain separately hashed. Native unmodified model outputs
match byte for byte before and after each campaign.100/POT100 checkpoint,
input manifests and native logits were compared exactly. All four prepared
weight containers have identical SHA256
`ec21e82329fe6a9424381d45d01ce8c20e9fac846af7912c1e13c053388979e1`.

The224 capture uses `capture_vision_receiver.py --image-size 224`; its report
retains the exact call selection and input. Earlier same-image768 receiver
evidence is in the existing full-row capsule and is not copied here.

## Validation and resource scope

The final audit checks29,520 layer calls and507,780 saved certificate records.
It independently reconstructs prepared checkpoint weight codes/scales,
recomputes metrics from logits/labels, checks every mode/tail and derives
conditional traffic counts. It does not rerun every hidden native activation;
source-bound correctness also relies on exact-rational/code/impulse unit tests.
The19 affected numerical tests passed before these runs.

CPU-only services used two cores, MemoryMax1800MiB, MemoryHigh1500MiB,
MemorySwapMax0; no new model/data download or GPU run. Peak process RSS across
model campaigns was1,108,328KiB, measured by process resource accounting.
CPU execution times in logs are reference-program measurements only.

Typed scales matter: arbitrary linear scales require4B; the declared POT
exponent encoding requires2B. Historical `hypothetical_scale_bytes_int16` values
are explicitly counterfactual for linear scales; the final auditor derives
compatible bytes instead. Encoded byte inventories do not prove an implemented
layout, physical transfers, supported low-bit arithmetic, cycles or energy.
