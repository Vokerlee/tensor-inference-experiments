# SANA causal last-projection bounds — 2026-12-02

Complete native two-step SANA-Sprint0.6B capture and local projection probes:
28 blocks,56 invocations,16 evenly spaced rows each. The hooked and unhooked
native latent outputs match byte for byte. All310 arrays in the portable capture
also match the original discovery capture. This does not execute a quantized
complete generator or evaluate final generated images.

The fixed receiving model uses data-independent INT8/POT weights over K256/N128.
The current activation range determines source scales. Gates and carried-residual
norms are available before the receiving multiplication. Extra FP64 products are
research references; they never enter the precision decision.

## Local physical-panel comparison

Counts cover896 sampled rows and8064 disjoint output panels. Each panel receives
its own residual-relative budget. The stochastic contract divides a row failure
probability of2^-10 among panels; finite16-bit probability thresholds have a
mean-bias allowance. The deterministic control uses an actual RNE source-error
norm and a fixed weight-norm bound, without random bits.

| Local norm budget | Stochastic panels accepted | Entire rows accepted | Deterministic panels accepted |
|---|---:|---:|---:|
| 1% | 5 /8064 | 0 /896 | 0 /8064 |
| 2% | 212 /8064 | 0 /896 | 0 /8064 |
| 5% | 2413 /8064 | 145 /896 | 90 /8064 |
| 10% | 5899 /8064 | 554 /896 | 1124 /8064 |

These are different guarantee contracts, not evidence that stochastic rounding
has smaller measured error. Eight preserved realizations are insufficient to
validate rare failure probabilities. Both bounds concern the local ideal linear
contribution before output stores. Native-weight error, accumulation, BF16 stores,
subsequent propagation and final task quality are separate.

The initial loose global bound accepted0/896 rows at1–5%,8/896 at10%. A stronger
fixed-weight global bound accepted83/896 at5%,448/896 at10%. Their complete
summary reports and executed sources are supporting attachments. Full array
restoration/replay in this capsule covers the current physical-panel probe.

## Scope and hardware boundary

The selected last projections total190,253,629,440 MACs:16.964% of the two-call
denoiser and3.2123% of the recorded complete cold-prompt request. The scope check
matches all56 observed shapes against the complete component profile. These are
MAC coverage fractions, not energy shares. Operand precision does not reduce
mathematical MAC count.

At5%,751/896 sampled rows still need at least one BF16 panel. Mixed output-panel
modes therefore do not automatically eliminate the producer's BF16 source storage.
The attached scope/retention ledger separates partial-vector counts and source
representation conditions. INT8K256/N128 is a proposed mode; no switching,
packing, memory-port or RNG cost is hidden in an energy/timing claim. Internal
K-sum retention and emitting every partial have different output-traffic costs.

## Reproduction and integrity

Three complete JSON reports are losslessly compressed with source/payload hashes.
`evidence.json` maps every preserved array/source/check/log to its SHA256 and byte
count, deduplicating identical files. Model weights are omitted. Restore all28
owned weight NPZs from the pinned local checkpoint with
`scripts/projection_probe_data.py`; exact array and complete-file hashes are
checked. No download is performed. See `docs/stochastic-projection-risk.md`.

Immutable source refs:

- `snapshot/sana-projection-capture-2026-12-02`: native capture4f3d437c.
- `snapshot/stochastic-projection-v1-2026-12-02`: first portable probe1c42470b.
- `snapshot/stochastic-projection-control-2026-12-02`: final probe/auditor08c049c4.

The NumPy/stdlib auditor independently replays28 weights,56 calls,448 stochastic
realizations and20,643,840 source-code values. Fresh capsule restoration passes
the same audit. All896 prior stochastic arrays remain byte-identical after adding
the deterministic baseline. Eighteen focused tests pass. Native network mathematics,
capture alignment and statistical RNG independence remain inherited; FP64 replay
is not an outward-rounded target-device certificate. The environment supplement
was recorded after the campaigns from the unchanged active installation.
