# Complete finite packet-grouping evidence

Canonical source: `d7686fa9deaa4bbdb24269af47a39261af27d57e`, immutable tag
`research/packet-grouping-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49063172556),
job `150919294594`, succeeded with eight tests and a separate auditor.

`evidence.zip` preserves all six files: `binary.json`, `mixed.json`,
`perturbations.json`, `negatives.json`, `report.json` and `audit.json`.
`hosted.log.gz` retains the full job log. `manifest.json` binds both archives,
every member and all six executed source files by SHA-256. The ZIP is 64,692
bytes; the compressed log is 72,582 bytes. No local numerical replay occurred.

Every prescribed eligibility field retains its complete choices, actual greedy
and optimal plans, counts and all suffix values. The joint/edit comparisons are
factorized by these complete tables, fixed enumeration order, full row digests
and complete slack histograms. They do not sample selected successful pairs.

The auditor imports neither producer nor planner. It independently enumerates
all small feasible suffix tilings, verifies the longer negative families by
suffix recurrences and matching maximum-length lower bounds, and rejects four
deliberately corrupted evidence variants. All 32 sizes of both prescribed
negative families include every choice, packet and public-panel plan.

These are finite combinatorial checks under an explicit eligibility/price
contract. They do not execute native GEMM, derive eligibility from a neural
network, measure hardware cycles/energy or prove general scientific novelty.
See the [interpretation](../../2026-12-13-packet-grouping.md).
