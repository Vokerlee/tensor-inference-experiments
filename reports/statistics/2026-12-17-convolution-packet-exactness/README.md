# Exact shared-scale packets across convolution lowerings

This replay uses 12 archived LTX input groups and 20 SANA input groups.
Each group is a $4\times4$ BF16 tile with 256 channels. The same covering
power-of-two INT4 quantizer with round-to-nearest-even is applied to
the whole raw group before either lowering. The array-side flows use
one 256-lane packet per direct tap and output location or per Winograd
plane, under the stated dense mapping. Four deterministic synthetic
signed filters are evaluated with exact accumulation. The masks cover
a dense $3\times3$ filter and two adjacent taps in its center row. The
latter also uses a specialized integer three-product identity per
output row. These are controlled filters on archived activations.

## Range and divisibility at a shared exponent

For integer prepared values $z_i$, choose the smallest nonnegative
exponent increment $h$ such that the peak fits the code range
$[-7,7]$ at step $2^h$. The packet is exactly encodable if and only if
every entry is divisible by $2^h$. Larger increments cannot repair
an inexact packet at the smallest covering step. The Winograd
activation transform has coefficients in $\{0,-1,1\}$ with at most
four terms per plane. Prepared values therefore lie within $[-28,28]$,
so this test needs at most two low bits of source codes. One low bit
requires only unsigned parity of the support. Two low bits require
signed residues modulo four. An online implementation could recompute
these from ready words or carry them at a storage cost.

The audit verifies an integer change of basis for the Winograd input
transform. On the 16 tile coordinates the diagonal coefficients are
nine ones, six twos, and one four. Its linear residue image contains
$2^9$ states modulo two and $2^{24}$ states modulo four per channel.
Thus it takes at least 9 or 24 bits per channel, respectively, in a
retained linear message that can distinguish an all-zero transform of
unrestricted residues from a nonzero transform.
Any sketch kernel must be contained in the transform kernel. An already
computed nonlinear OR decision needs only one final status bit. The
replay verifies the transforms on all 16 source impulses and enumerates
the reachable parity states by spanning those impulses.

## Packet decisions and payload

With realized peaks, every admitted INT4 packet in these input groups
fits at the original scale. None of the 59 overflowing dense Winograd
packets or 40 overflowing two-tap Winograd packets was divisible at its
covering exponent. Thus low-bit observation provides an exactness check,
but it recovers no overflowing packets in these specific 256-lane groups.
The specialized two-tap path stays in range on all 32 input groups.

The payload below charges 128 B for an exact 256-lane INT4 packet and
256 B when using an INT8 fallback at the original scale. The table
assumes a packed link, counts each issue payload once, and excludes
headers, weight traffic and service. Both formats carry the same exact
prepared integers once their steps are applied.

| Filter and route | Packets | Exact INT4 with realized peaks | Groups with all packets exact INT4 | Mixed payload |
| --- | ---: | ---: | ---: | ---: |
| Dense, im2col | 1,152 | 1,152 | 32 | 147,456 B |
| Dense, Winograd | 512 | 453 | 1 | 73,088 B |
| Two taps, im2col | 256 | 256 | 32 | 32,768 B |
| Two taps, Winograd | 192 | 152 | 1 | 29,696 B |
| Two taps, specialized integer | 192 | 192 | 32 | 24,576 B |

Using the summed absolute support maxima as an early upper bound
certifies 27 dense and 2 two-tap Winograd packets, and 115 specialized
two-tap packets. With that early rule, the two-tap Winograd payload is
48,896 B and the specialized payload is 34,432 B. Both exceed the
32,768 B direct payload under the same early rule. Evaluating a peak
after the transform uses more of the pipeline and reverses the payload
ranking in this scope.

A sign-aware interval from the minimum and maximum at each source
position certifies 89 dense and 18 two-tap Winograd packets, and 184
specialized two-tap packets. The corresponding two-tap payloads are
46,848 B for Winograd and 25,600 B for the specialized route. Thus the
choice of an early observer itself changes which specialized route
saves input payload. This interval uses separate source positions and
leaves out correlations across positions within a channel.

## Error after the common spatial and vector boundaries

An exact preparation and fallback produce the same spatial output as
direct convolution of the common encoded source. The raw BF16 control
also agrees across lowerings. Forced INT4 preparation uses the smallest
covering step and clips no codes, but rounds the prepared integers
when they are not divisible. The diagnostic vector continuation applies
ReLU followed by disjoint horizontal differences. Relative RMS below
pools squared error and reference energy across the captured groups.

| Filter and route | Extra spatial error from forced preparation, encoded source reference | Total spatial error, BF16 reference | Total error after ReLU and difference, BF16 reference |
| --- | ---: | ---: | ---: |
| Dense, im2col | 0.000% | 55.608% | 70.313% |
| Dense, Winograd | 23.417% | 61.879% | 81.492% |
| Two taps, im2col | 0.000% | 33.845% | 40.764% |
| Two taps, Winograd | 28.404% | 44.470% | 45.414% |
| Two taps, specialized integer | 0.000% | 33.845% | 40.764% |

Preserving the encoded source exactly addresses the additional error of
preparation. The original shared raw quantization produced substantial
error under this synthetic filter and receiver protocol. Model accuracy,
hardware accumulator rounding, bank/transform timing and actual energy
remain outside the replay.

## Evidence

The [final CPU replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50151818307)
verifies 50,625 constructed integer supports and 32 matched archived groups.
It agrees exactly with both earlier runs on their shared counters. The
[manifest](index.json) binds the exact workflow, capture and code identities,
the original hosted logs, and the complete numerical ledger.
