# Native matrix-source changes, packing comparisons and tolerance controls

**Status:** frozen directed falsification passed on the first attempt at
`6ee65d3eb457ba3bc0650ddaa91e086671da3e0b`, immutable tag
`research/directed-packing-source-20261213`;
[run49114616819](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49114616819).
The preceding [record/source-walk compilation](2026-12-13-packing-comparison.md)
remains unchanged. This test uses one existing geometry and other static plans,
with mandatory zero-point and nonzero source-error controls.

## Native producer and actual source aliases

BF16 operands have shapes M16,K128 and K128,N256. N256 means two native N128
output panels; no M128 rule is assumed. The declared arithmetic models H/L
use separately rounded FP32 products and respectively balanced/left-associated
FP32 summation, then round the output to BF16. They are not measurements of
host/GPU/device speed, and the actual device reduction tree is unspecified.

A sparse, fully recorded matrix construction gives output(9,0) values
`63.625 + 2^-18` under H and `63.625` under L. The latter is a BF16 midpoint;
the BF16 outputs are63.75 versus63.5. Other first-column values are63.5, and
remaining columns are fixedone orzero. No H/L values are teacher-forced.
All67,584 operand words and16,384 output-to-trace bindings were checked.
Twelve unique traces retain every product/addition/cast; identical operands
and order are checked before trace reuse. The producer admits cheap scalar
specialization and cannot establish an optimal reference-acquisition lower bound.

The4x4x256 result feeds the unchanged valid3x3 NHWC source walk:20 pair/tail
occurrences, logicalcell256/merged512. Source IDs6,7,9,8 form a real four-cycle.
Static planA merges occurrences(window,pair)=(0,3),(2,1),(3,1); planB merges
only(1,2). All remaining pairs split and all four tails stay single. Window
coordinates are row-major. The candidate accepts explicit caller plans; it
compiles local record-byte tables into a quadratic binary polynomial without
hardcoding this cycle or a codec-specific XOR formula.

## Byte comparisons and the strong control

The proposed record16B `<Bf11x>` stores mode, FP32scale and reservedzero bytes,
then signedINT8 or originalBF16 payload. Mode0 is symmetric8 low; mode1 is
identityBF16; newmode2 stores signed-offset codes with implicitcenter128.
Mode2 is scoped to this positive, zero-point0 family. General offsets would
need their own metadata. Integer MAC/offset-correction hardware is not assumed.

Both codecs follow inspected ordinary containing-scale rules after binary64
range division: upwardnormalFP32 M/127 for symmetric8, or M/255 with
zero-containinglower0 for zero-point8. Division/reconstruction round to FP32,
with integerRNE codes and BF16 reconstruction. Original NumPy providers are
hashed text only, not imported or treated as backend-conformance evidence.
The guard bounds maximum absolute BF16 source-reconstruction error by epsilon;
failed groups retain their original source. At epsilon0 every final record is
bit-exact. At positive epsilon the two plans may reconstruct different values:
continuation equivalence and final-network accuracy are NOT established.

At epsilon0 the independently checked total record bytes are:

| Codec / filler | L: A / B | H: A / B | H/L winner changes? |
|---|---:|---:|---|
| symmetric8 / ones | 9,744 / 9,776 | 11,280 / 10,800 | yes |
| symmetric8 / zeros | 9,744 / 9,776 | 10,768 / 9,776 | yes |
| zero-point8 / ones | 18,960 / 18,992 | 17,424 / 17,968 | no |
| zero-point8 / zeros | 9,744 / 9,776 | 9,744 / 9,776 | no |

Let J be the signed sum of the three A-pair disagreements minus the B-pair
disagreement. Cycle parity forces J to0or2. The exact byte-contrast ranges,
versus independent-per-occurrence bounds, are:

| Codec / filler, epsilon0 | Exact A minus B | Independent bounds |
|---|---:|---:|
| symmetric8 / ones | [-32,480] | [-288,736] |
| symmetric8 / zeros | [-32,992] | [-544,1504] |
| zero-point8 / ones | [-544,-32] | [-800,224] |
| zero-point8 / zeros | [-32,-32] | [-32,-32] |

Consequently A is strictly cheaper than B for **every source in the declared
zero-point family**, even though the independent bound cannot certify that
for one fillers. This is a source-independent ordering for this supplied
family/geometry/plans, not a way to compute unknown network values for free.
Structural source aliases explain the improvement; no measured statistical
correlation or new generic graph-solving theorem is required.

The frozen epsilon controls were0,1/512,1/256,1/128,1/4. All24 native local
cases and120 complete guarded records were retained. At epsilon1/256 the
zero-point family is entirely low-safe. At epsilon1/128 symmetric one-fill
singletons become safe while mixed pairs still fail. At epsilon1/4 all local
cases are low-safe and both models have the same header-only contrast-32.
Thus changing the codec or tolerance changes the comparison interaction;
the symmetric epsilon0 reversal is not universal across quantizers/contracts.
A source-error allowance is not a network quality budget.

## Complete check, reproduction and research decision

Eight unit tests and the independent rational audit passed. The audit checks
literal scalar source identities, all24 native cases/120 serialized records,
20 coefficient sets, all320 assignments of four active comparison variables,
and40 profiles bound to actual matrix outputs. Coefficients of the other twelve
variables cancel; individual absolute costs over all2^16 sources were not
enumerated. Six corrupted alias/plan/decode/record/output/coefficient examples
were rejected. The auditor imports no candidate/producer/feeder/NumPy/Torch;
only immutable rational IEEE primitives are reused.

At the immutable tag with pinned Python3.12.16 and the sparse workflow files:

```sh
python -m unittest discover -s tests -p test_directed_packing.py -v
python scripts/probe_directed_packing.py --output results/directed-packing
python scripts/audit_directed_packing.py results/directed-packing
```

The output directory must be fresh. No additional packages/models are needed.
[Full evidence](statistics/2026-12-13-directed-packing/README.md) retains allnine
members and the complete log/source bindings. Tests/producer/auditor used
0.07/0.16/1.50CPU seconds,1.35/0.46/1.58wall seconds and
17,288/26,900/26,552KiB maximumRSS. These are verification resources only.
Local work used text/metadata/hashbytes, with no numerical execution.

This supports a restricted comparison-analysis example, not a new general
scientific apparatus or practical inference optimization. The source family
is supplied and highly specialized. Cheap selector/reference and lossless
dictionary encodings are legitimate competitors; another affine provider with
free per-cell offsets is stronger than this zero-containing control and was
not executed. Observer/guard/codec/retention/service and continuation costs
are not part of these exact RECORD-BYTE scores. No NN prevalence, target
energy/cycles, backend conformance, final-task quality or simulator speedup is
claimed. A useful fidelity-selection method still needs a causally available,
paid source contract and a full strong reference comparison; extending this
four-cycle into another numerical sweep would not supply that missing result.
