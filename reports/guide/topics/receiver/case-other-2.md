# Receiver · case · additional studies · 2026-12-16 to 2026-12-20 (2)

[Propagation through nonlinear operations and joins](../receiver.md) · [Reading order](../../README.md#reading-order) · [Day links](../../../catalogue/README.md)

| Read | Role | Report | Finding or title | Basis |
|---|---|---|---|---|
| P2 | case | [2026-12-18-shared-activation-late-gradient](../../../statistics/2026-12-18-shared-activation-late-gradient/README.md) | Saved activation for a genuinely different late GEMM | comparison |
| P2 | case | [2026-12-20-gradient-argument-handoff](../../../statistics/2026-12-20-gradient-argument-handoff/README.md) | The FC2 argument copy is an earlier handoff for exact retention | comparison |
| P2 | case | [2026-12-20-gradient-line-ownership](../../../statistics/2026-12-20-gradient-line-ownership/README.md) | Whole-line retention between forward FC2 and its weight gradient | comparison |
| P2 | case | [2026-12-20-gradient-projection-retention](../../../statistics/2026-12-20-gradient-projection-retention/README.md) | Does a two-template weight-gradient contract reduce activation rank? | comparison |
| P2 | case | [2026-12-20-gradient-result-port](../../../statistics/2026-12-20-gradient-result-port/README.md) | Shared result SRAM as an alternative to exact activation packing | comparison |
| P2 | case | [2026-12-20-gradient-reversible-retention](../../../statistics/2026-12-20-gradient-reversible-retention/README.md) | Reversible BF16 retention meets the payload budget before it meets the live budget | comparison |
| P2 | case | [2026-12-20-gradient-spill-transport](../../../statistics/2026-12-20-gradient-spill-transport/README.md) | Transporting exact operands through spare result SRAM | comparison |
| P2 | case | [2026-12-20-gradient-streamed-landing](../../../statistics/2026-12-20-gradient-streamed-landing/README.md) | Streaming the early FC2 input makes exact late retention feasible | comparison |
| P2 | case | [2026-12-20-gradient-stripe-retention](../../../statistics/2026-12-20-gradient-stripe-retention/README.md) | A static K-stripe placement matches the late-gradient hint | comparison |
| P3 | case | [2026-12-16-receiver-size-threshold](../../../statistics/2026-12-16-receiver-size-threshold/README.md) | Byte thresholds for a certified early panel write | title |
| P3 | case | [2026-12-16-shift-radius-receivers](../../../statistics/2026-12-16-shift-radius-receivers/README.md) | Shift radius and selective refinement across matrix/vector receivers | title |
| P3 | case | [2026-12-16-streamed-receiver-admission](../../../statistics/2026-12-16-streamed-receiver-admission/README.md) | Streaming receiver admission for convolution and GEMM | title |
| P3 | case | [2026-12-17-coordinate-protection](../../../statistics/2026-12-17-coordinate-protection/README.md) | Coordinate protection and the information available at vector receivers | title |
| P3 | case | [2026-12-17-folded-receiver-projection](../../../statistics/2026-12-17-folded-receiver-projection/README.md) | Folded receiver observations before the wide operand deadline | title |
| P3 | case | [2026-12-17-observed-receiver-box](../../../statistics/2026-12-17-observed-receiver-box/README.md) | Observed-output relative certificates and checkpoint recourse | title |
| P3 | case | [2026-12-17-parametric-receiver-admission](../../../statistics/2026-12-17-parametric-receiver-admission/README.md) | Admission when the receiver coefficient arrives late | title |
| P3 | case | [2026-12-17-piecewise-receiver-observer](../../../statistics/2026-12-17-piecewise-receiver-observer/README.md) | Exact secant bounds at piecewise vector receivers | title |
| P3 | case | [2026-12-17-prefix-receiver-direction](../../../statistics/2026-12-17-prefix-receiver-direction/README.md) | What a useful wide prefix can tell us about a narrow tail | title |
| P3 | case | [2026-12-17-receiver-bank-service](../../../statistics/2026-12-17-receiver-bank-service/README.md) | Banked service for partial im2col and Winograd receivers | title |
| P3 | case | [2026-12-17-receiver-certificate-frontier](../../../statistics/2026-12-17-receiver-certificate-frontier/README.md) | Numerical certificates and their latest useful arrival | title |
| P3 | case | [2026-12-17-receiver-panel-support](../../../statistics/2026-12-17-receiver-panel-support/README.md) | Convolution readouts and dense output panels | title |
| P3 | case | [2026-12-18-receiver-credit-ownership](../../../statistics/2026-12-18-receiver-credit-ownership/README.md) | Credit ownership and release visibility in matrix/vector pipelines | title |
