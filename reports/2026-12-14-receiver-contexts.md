# Restricted receiving contexts and common quantization actions

This finite reference checks whether a round-to-odd cache can preserve a
receiving operation's admissible FP8 actions. It uses known round-to-odd
rounding; it does not introduce a new rounding mode or establish scientific
priority for a general method. In particular, Boldo and Melquiond's
[AddOddEven lemma](https://guillaume.melquiond.fr/doc/08-tc.pdf) is a direct
late-addition prior, and [RLibm-All](https://doi.org/10.1145/3498664) already
uses query-preserving intermediates.

## Declared numerical interface

Sources are finite BF16 values in `[-1, 1]`, with signed zeros identified.
The fixed absolute output allowance is `1/16`; the receiving arithmetic is
either BF16 or FP32 round-to-nearest/ties-even with gradual underflow.
The legal future context is a normal power-of-two gain no larger than one,
then an addition of a native word of the **same receiving format**. The
prototype rounds the product and addition separately and excludes nonfinite
results.

The source is encoded before the future context is supplied. The runtime
reader receives a packed frame, source identity/epoch and the disclosed
context; it receives no original tensor or parent maximum. Every target
action names E4M3FN or E5M2 and an E8M0 scale exponent from `-127` to `127`.
Only codes with a defined finite FP32 decoded value are admitted.

A passing action may emit **any** operand within the allowance. Values in
the receiving result's central allowed region are emitted as zero. Original
nearest-code words, fresh least-covering scales, arbitrary later operations
and final-network quality are separate contracts. The 11/13-bit labels are
a proposed software cache encoding, not native matrix operand types.

## Executed result

Source revision: `811f0f68a7faa5c1dd04ed9bec211f485e01b5f7`;
tag: `research/receiver-contexts-source-20261214`.
[Hosted run 49246237101](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49246237101),
job `151504779522`, succeeded on its first attempt.

- Eight arithmetic/interface contracts passed.
- All **32,513** source words in the bounded BF16 alphabet were encoded and
  decoded. The represented image contained **1,793** states for the BF16
  receiver and **5,889** for the FP32 receiver, fitting 11 and 13 fixed bits.
  These are constructive upper bounds, not minimum-bit results.
- **42** selected source rows, four gains and eight biases produced **1,344**
  full 128-position trajectories. This context family is finite; exhaustive
  source encoding is not exhaustive context verification for every source.
- **1,370,880** format/scale evaluations across both original and represented
  paths agreed. Full masks cover all 255 scale headers per format; this is
  not merely endpoint agreement or successful selected examples.
- **94** output words changed while their central-region/outside-word
  observations, common action sets and valid emitted operands were preserved.
- Six prescribed corruptions were rejected: source-label binding, header,
  native product, native result, one action-mask bit and an emitted code.

The auditor imports neither candidate nor producer. It uses integer units of
`2^-300`, independently decodes native/FP8 words, finds nearest native words
by binary search, evaluates every declared action and checks every emitted
code against the **original** receiving output. The candidate uses exact
rational arithmetic and existing finite-codebook helpers. No local numerical
replay, model, package installation or target kernel was used.

## Counterexamples retained

Eight complete control traces include:

- Ordinary nearest rounding on the same source grid can falsely permit E4.
- A gain above the ceiling, a non-power-of-two gain within the ceiling, or
  a wider bias/addition sequence can invalidate the represented decision.
  A maximum-gain hint alone is insufficient for this larger cache.
- Using BF16 addition to model an FP32 target can permit E4 even when the
  actual FP32 row has **no** admissible E4 scale. E5 may remain feasible.
- A coarser round-to-odd grid merges two BF16 sources with different actual
  E4-existence answers. This is a restriction within that encoding family,
  not a lower bound for arbitrary encoders.
- A normal-valued fused/unfused example produces zero versus a nonzero
  result but preserves the common valid quantization actions.

The checked runtime refuses incompatible gain/menu/model/header/identity
contracts. Unchecked control traces deliberately use changed interfaces.

## Storage controls and practical limit

The table gives actual byte frames on three fixed 128-word inputs. Source
identity/epoch descriptors remain external on both sides. The RTO frames
include an eight-byte contract/length header; raw/prefix/palette frames are
produced by the existing lossless codec and decoded independently.

| Constructed input | Best exact frame | BF16-receiver RTO frame | FP32-receiver RTO frame |
| --- | ---: | ---: | ---: |
| All zero | 6 | 184 | 216 |
| Alternating `+1` / `-1` | 25 | 184 | 216 |
| Dispersed bounded source words | 259 | 184 | 216 |

An exact bounded-alphabet index needs a 240-byte payload before its own
descriptors. RTO payloads alone occupy 176/208 bytes. These examples show
both a strong lossless advantage and a smaller RTO frame; they do not measure
neural source prevalence, physical transactions, energy or complete service.
Packing, preparation, reconstruction, headers, vector operations and fallback
must be charged. No receiving GEMM or native 11-bit instruction was evaluated.

## Full evidence and reproduction

[Statistics directory](statistics/2026-12-14-receiver-contexts) contains
`evidence.zip`, `hosted.log.gz` and `manifest.json`. The ZIP preserves all
seven files: source rows/caches, exhaustive source map, complete trajectories,
controls, lossless/RTO wire frames, producer report and independent oracle audit.
Full oracle vectors and all action bits are retained, not just checksums.

The ZIP is **222,991 bytes**, SHA256
`168bb3d7f2c3fc5ed2679198d8027bdfac1b366195f2f24b33c401889f967fc4`;
raw members occupy **6,794,298 bytes**. The full hosted log is 369,915 bytes
before gzip. Eleven source/dependency hashes and the frozen protocol hash
`a04ca8778671c10f9dc7cf6c3384aef69f2e8ae99837b541c7bdd3ccf89b929b`
are recorded in the manifest.

At the source tag, with Python **3.12.16** and no additional packages:

```sh
PYTHONPATH=scripts python -m unittest discover -s tests -p test_receiver_contexts.py -v
PYTHONPATH=scripts python scripts/probe_receiver_contexts.py \
    --output results/receiver-contexts \
    --protocol-sha256 a04ca8778671c10f9dc7cf6c3384aef69f2e8ae99837b541c7bdd3ccf89b929b
PYTHONPATH=scripts python scripts/audit_receiver_contexts.py results/receiver-contexts
```

Hosted wall times were 0.69 s for contracts, 79.01 s for the producer and
7.32 s for the independent audit; maximum RSS was below 55 MiB. These are
verification-computer resources, not modeled-device timing or energy.
The conditional general argument and its priority remain separate from this
successful finite experiment. Do not infer universal context preservation.
