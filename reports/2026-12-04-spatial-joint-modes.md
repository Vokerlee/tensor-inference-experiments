# Joint allocation changes the bandwidth/work tradeoff

Choosing dropped rows and precision together yields useful measured tradeoffs
against pruning-first controls. It does not establish a universal task-quality
or energy advantage. Transform-free controls and fixed5/6/7-bit baselines remain
essential; all favorable and unfavorable trajectories are retained.

## Matched full-network results

Four runs reuse the same previously examined 100/200 inputs, pinned ConvNeXtV2
Tiny, native224px preprocessing, original1000-class head and eighteen MLP-output
projections. Input hashes, processed tensors, prepared W8 descriptors, geometry
and native outputs match the earlier reports exactly. Products are actual
CPU INT8/INT32 with ordered FP32 rescaling and folded Haar inverse. There is no
new training, network calibration, download or fresh holdout claim.

The local allocator selects0/4/6/8-bit modes from directed error bounds against
fine8. t4/t6 mean squared-error budgets norm/16 or norm/64. mu is a fixed
byte-equivalent retained-row price, not physical energy. Haar protects its
low-frequency row; identity controls remove that transform and protection.
No extra matrix multiplication or receiving output enters selection. Lagrangian
allocation and feasible mixing are known methods, not a generic novelty claim.

Source B includes the existing aligned source layout and real tails, derived
from every saved mode. It is not physical traffic or a packed model replay.
Native agreement counts equal top1 predictions; L2 refers to aggregate logits.

|200 inputs: case|mu|Correct|Native agreement|Logit relative L2|Source B|Whole mathematical MAC skip|
|---|---:|---:|---:|---:|---:|---:|
|native|0|173|200|0.00000|-|0.000%|
|pot6|0|174|193|0.12369|1303180800|0.000%|
|pot5|0|173|191|0.26330|1088908800|0.000%|
|pot7|0|172|198|0.05710|1517913600|0.000%|
|energy-t4|0|170|193|0.17585|946707456|6.072%|
|energy-t6|0|173|197|0.07521|1218107520|1.587%|
|identity-energy-t4|0|168|186|0.28536|1157730496|0.487%|
|identity-energy-t6|0|177|194|0.12455|1364466304|0.054%|
|energy-t4|1536|171|187|0.20555|1035472832|9.033%|
|energy-t6|1536|175|197|0.07446|1272109568|2.474%|
|identity-energy-t4|1536|171|190|0.24269|1278311360|2.843%|
|identity-energy-t6|1536|175|193|0.11998|1385360896|0.132%|

At mu0,t4 Haar uses13.06% fewer source bytes than direct5 and removes6.07% of
whole mathematical MACs, but gives170 correct versus173. Its173/197 t6 result
uses6.53% fewer bytes than direct6, which gives174/193. At mu1536,t6 gives
175/197 and2.47% mathematical-MAC skipping with2.38% fewer bytes than direct6.
These are exploratory task samples, not population accuracy superiority or
quality-equivalence evidence. Identity t6 reaches177 correct at mu0 but uses
more source bytes than direct6; a higher small-sample count does not establish
an accuracy improvement. Larger mu can reduce matrix work while increasing
source size: those resources must not be conflated.

At100 inputs, mu0 Haar t4/t6 gives80/97 and81/98, with472715136/607827008 source B.
At mu1536 the same cases give80/97 and81/97, with517192704/634268224 B.
Direct5 gives81/95 at544454400 B; direct6 gives80/97 at651590400 B. The complete
33-row CSV retains identity trajectories and paired gains/losses versus both
fixed baselines. Both input sets were used before this controller study.

## Controller and inverse are not free

Each packet searches a bounded integer price domain and then admits feasible
boundary changes. On200 inputs, each joint policy performs59.1–61.4million
nominal64-bit score comparisons, versus10.3million compare/exchanges for the
older exact row ordering. The operations differ in width, state and routing;
their counts cannot rank energy. Source work is charged once per source,
whereas receiving products repeat across N128 panels.

Haar additionally requires transforms, error observation and inverse execution.
For mu0,t6, the saved200 trace has8588822 inverse N128 vector additions and
14467164 matrix-vector issues. Direct6 has no inverse and15052800 issues.
Serial control or inverse service could erase matrix savings. A parallel
controller needs charged registers, ports, buffers, readiness and physical
implementation evidence. No source-byte or CPU-runtime result proves energy.

This retains a useful joint precision/row candidate while making controller
cost the next gate. It does not select always-on Haar as the dissertation core.

## Evidence

[The capsule](statistics/2026-12-04-spatial-joint-modes/README.md) retains six
reports and all37 logical attachments. Independent audits cover43200 selected
calls,1965600 joint packets and51904512 prepared W8 codes. Parent identity checks
verify exact native/input/weight/geometry agreement. Audit scope excludes fresh
hidden-activation reconstruction and a second inference implementation.
The [direct-bit controls](2026-12-04-spatial-odd-model-controls.md) remain the
primary simple reference. Source/public code is pinned atbe09fd7101595efa482c56ac0760e7803a09441d.
