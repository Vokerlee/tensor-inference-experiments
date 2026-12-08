# Nearest-tie operand holds on contiguous LTX inputs

[Index](index.json) retains three complete compressed payloads: the preliminary
adjacent-value control, the stronger last-nonzero control with an exact offline
dynamic program, and the independent audit. All per-operator and per-cohort
records remain available, including lost holds.

Twelve existing BF16 archives cover 128 native consecutive tokens in each CFG
branch. Each width visits 31,457,280 values in 7,680 independent sixteen-row
K256 cohorts. Current-row power-of-two grids at 4/6/8 bits are distinct from
the continuous-amax grid in earlier code-compression experiments.

Only exact nearest ties may change; RNE zeros and every element's squared
source error remain unchanged. The final control retains its last nonzero
operand through zero bypass. The dynamic program knows future values inside
a cohort and is an optimistic bound, not a live implementation.

The audit enumerates all 4,096 length-four sequences over a declared eight-value
alphabet, checks 195,840 finite-BF16 grid values against a separate framework,
and recounts all 46,080 saved cohort-policy records. These checks do not prove
task quality or hardware energy. The exact numerical contract, prototype
hashes, historical source hashes and bounded resource records are in
[evidence](evidence.json).

Reproduction needs the old source archives, `scripts` on `PYTHONPATH`, and all
five preserved source files together. Run the adjacent and last-valid screens,
then the audit. No weights or new capture are needed. Gating, retained product
availability and accumulation remain separate hardware obligations.
