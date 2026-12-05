# Finite source feeder: stronger reuse removes a large apparent F2 advantage

Channel-major order and a moderate source cache remove much of the source-read
advantage that F2 appeared to have over window-major direct convolution. This
is a finite address/service study, not matrix execution, new network inference,
a hardware speedup or an energy measurement. All weak and stronger controls
remain in the [evidence capsule](statistics/2026-12-05-finite-window-feeder/README.md).

## Proposed format and explicit contracts

The proposed producer emits128 channels of one source pixel per cell. BF16
uses128 16-bit SRAM words; packed INT8 uses64 code words plus one16-bit exponent.
This channel-contiguous producer ordering is an assumption, not a confirmed
target interface. Padding and metadata consume storage and transfers.

Actual recorded decoder profiles select128,512 and1024 source channels:
SANA's `decoder.up_blocks.4.0.conv`, SDXL's
`decoder.mid_block.resnets.0.conv1`, LTX's `decoder.conv_in.conv`, and Wan's
`decoder.mid_block.resnets.0.conv1`. The experiment constructs a6x6 source cohort
with valid3x3 convolution. LTX/Wan contribute one spatial slice only; temporal
accumulation, causal boundaries and complete3D scheduling are not validated.
No models or additional neural inputs were downloaded.

The generic source SRAM has128 banks,1024 words per bank and16-bit words. Its
capacity is256KiB, not a claim about a target im2col or argument buffer. The
entire cohort remains resident. A separate cache has1024/4096/16384 source-word
slots; ingress and ready queues each hold two items. Source writes/reads have
independent aggregate limits of128 words per declared phase. Both1R1W and
shared1RW per-bank ports are checked. Reads never observe same-phase writes.

Cache hits deliver abstract source words: cache lookup, delivery ports, bank
routing and energy are unpriced. Prepared producer cells arrive at an assumed
rate; quantizer/statistic latency, upstream representation/fanout and inter-cohort
halo/overwrite handling are outside the contract. The sink accepts source-data
descriptors, not systolic-array vectors. Phase totals across request types
cannot rank convolution algorithms.

## Strong controls

Five gather types remain: a whole direct window, direct K groups packed across
kernel taps, a whole F2 window, F2 K slices, and four-tap F2 coordinate slices.
INT8 F2 coordinate readiness also requires the exponents of all16 window pixels
for that K slice. C128 INT8 direct convolution needs five256-value K groups,
not nine independently padded kernel-tap groups.

Both window-major and channel-major orders are tested for streaming gathers.
Channel-major keeps a source channel slice across spatial windows. The source
request multiset is identical, but downstream weights, partial-sum residency
and floating-point association may change; those obligations are not discharged
by this feeder witness. Coordinate streaming can recompute the first transform
stage, costing48 rather than32 additions per window/channel in the earlier
schedule; that work is not free or executed here. Whole-window capacity
failures describe a collector, not convolution infeasibility.

## Source reads under identical port and cache contracts

For C1024, INT8 and1R1W, physical16-bit source-word reads are:

| Cache words | Direct K, window order | Direct K, channel order | F2 K, channel order | F2 coordinate, channel order |
|---:|---:|---:|---:|---:|
| 1024 | 74880 | 42048 | Capacity rejection | 37728 |
| 4096 | 55872 | 18720 | 18720 | 18720 |
| 16384 | 18720 | 18720 | 18720 | 18720 |

At4096 words, strong direct reuse already reads the entire encoded source once.
At1024 words, F2 coordinate saves about10.3% of reads against strong direct
order, before transform/state/routing costs. It is not the roughly49% advantage
suggested by comparing against weak window-major direct order.

C512 shows the same reversal: at4096 cache words, direct window order reads
13248 words, while all three channel-major streaming controls read9360 once.
For C128 with16384 cache words, all five gathers read the source once:4608 BF16
words or2340 INT8-plus-metadata words. Thus fewer F2 multiplication vectors do
not imply fewer compulsory source SRAM reads than a strong implicit/direct
convolution. INT8's65/128 storage fraction is a representation benefit shared
by both algorithms, not a whole-system energy result.

## Independent verification and reproduction

The original180 cases contain132 feasible witnesses and48 capacity rejections.
Expanded288 cases contain228 feasible witnesses and60 rejections. Every original
case was re-executed with identical summary and compressed-witness hash. The
independent auditor reconstructs source mapping and canonical request coverage
without importing the scheduler or its generator. It checks94269 phases,
5016130 reads and3302856 writes, source tags, bank ports, read-before-write,
pinning/queue ownership, spatial coverage and profile/report hashes. Internal
cache-policy debug counters are not independent physical measurements.
Twenty-six affected tests pass. No numerical neural outputs are checked.

At source613068bf, reproduce the expanded campaign using the four archived
geometry parents and a new output directory. `--previous` accepts the original
180-case report, not an already expanded288-case report. The original source
9f73d67f generates the earlier180 cases.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_finite_window_feeder.py \
  --profiles reports/statistics/2026-11-30-decoder-geometry/{sana,sdxl,ltx,wan22}-decoder-meta-20261130-clean.json.gz \
  --previous results/finite-window-feeder-20261205/report.json \
  --output results/finite-window-feeder-replay
.venv/bin/python scripts/audit_finite_window_feeder.py \
  --source results/finite-window-feeder-replay/report.json \
  --output results/finite-window-feeder-replay-audit
```

Restore the original report from the capsule to its bound relative path for the
regression command. Compressed witnesses and all terminal commands are retained;
archive preservation is separately checked against189 Git blobs and three
compressed statistical payloads. Runtime RSS is reported only for host resource
control. Next discriminating questions are physical source/cache delivery,
scale placement, live writer readiness and complete matrix/output lifetimes.
No generic new banking algorithm, final quality, target timing or energy is
established by these data.
