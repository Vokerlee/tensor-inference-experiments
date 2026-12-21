# Phase-carrying returns for separately rounded Winograd

The [inverse guard check](../2026-12-21-winograd-inverse-guards/README.md)
showed that two exact paired returns cannot
recover separate nearest-even rounding to
even integers without the middle reduction's
phase modulo four. This control uses the
[four finite C128/N128 tiles and warm
calendar](../2026-12-21-paired-winograd-tile/README.md).
The reference here independently rounds each
plane to an even integer before exact inverse.
It differs from the earlier unrounded direct
cross-correlation reference. No new neural
network or device was run.

In each paired K issue put the shared plane,
with its declared sign, first. At the K seam
capture the signed partial sum modulo four.
Send one binary32 word representing
`4 * combined_sum + residue`.
Euclidean division by four recovers both
fields even for negative values. Decode the
two separately rounded contributions with
the residue before applying the inverse.
All 6,859 small signed triples and all four
full constructed tiles match the separate
reference, including the first corner.

With symmetric INT8 products and K256, the
paired dot magnitude is at most 4,129,024.
The largest packed value is 16,516,099,
inside the binary32 exact integer range
through 16,777,216. The largest unsigned
inverse magnitude bound is 18,580,608,
above that threshold. The separately
rounded plane contributions are even,
however, so an exact even sum in this range
still fits binary32. The even-lattice
argument applies to every partial inverse
sum whose magnitude has the same bound.
There is insufficient full-envelope
headroom for a third unrestricted phase bit.

The inherited zero-carry calendar still
uses eleven issues and a thirteen-tick
period with sixteen output slots if the
tagged return is decoded in the existing
inverse input service. The modeled first
corner is ready at tick seven. Inserting a
tick only on tagged paths gives two bank
conflicts at tick seven in the otherwise
fixed issue calendar. A uniform extra
tick moves all updates and removes those
bank conflicts, but the first corner is
then ready at tick eight. This check is
about update timing. It does not specify
RTL or establish a real decode latency.

Tagging both members of each paired triple
requires ten seam taps per tile, with
no phase held between returns. Tagging
only the plus return requires five such
taps and holding the tag until the minus
return consumes it. The fixed schedule
has five simultaneously live tags per
lane in that option, or 160 B across
128 lanes before alignment. Each option
also needs the intra-issue tag state
until its result is emitted. The result
slot calculation assumes the new operand
order can be supplied and the middle
partial sum is accessible. These are
explicit proposed interface capabilities.

```sh
python3 -B scripts/check_winograd_phase_return.py --output /tmp/winograd-phase-return.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50830745935)
at `c25d372f8f07dc6c8df49863a235f753594bf2e5`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
