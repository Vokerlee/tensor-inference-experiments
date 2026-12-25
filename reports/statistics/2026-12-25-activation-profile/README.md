# Approximate a delayed activation rule in 65 bytes

[Exact costs](result.json) · [Response representatives and anchor](../2026-12-25-activation-lift/README.md)

## Why this control

The moderate peak family needs at least 895 bits to recover every
requested first-beat code exactly. A different question is how
closely any 520-bit record can emulate those responses. This control
gives an attainable expected error using the same number of bits as
the early A4 record. It does not evaluate that A4 algorithm itself.

Choose each of 127 coordinates independently and uniformly from
the 132 BF16 representatives. The fixed entry is 1. Independently
choose one of the 21 second-beat peak probes uniformly. Loss is
the sum of squared response errors across the 127 coordinates,
measured in steps of the requested code. The program knows the
family, distribution and features of the quantizer.

## Program

Order the levels by the sum of their 21 code responses. This
integer label lies between 0 and 139. Give 115 coordinates four
bits each. Partition their label space into 12 bins of length 9,
then four of length 8. Give the last 12 coordinates five bits each,
using 12 bins of length 5 and 20 of length 4. At each coordinate
store only its bin. After the probe arrives, look up the mean
or upper median of its responses within the bin. Weight each
occupied level equally.

The checker builds the outputs of the specified token anchor from
the BF16 representatives using exact rational rounding. It checks
profile monotonicity and the squared distance identity for sums
within eight units, including all gaps. It packs a 65-byte record,
unpacks each answer and verifies its agreement with the table.
Cyclic shifts of the alphabet cover every level at every position.
This is exact for **this coordinatewise program** because the loss
adds across entries. No independence of the cycles is assumed.

| Response permitted | General lower bound | Program cost | Analytic upper bound |
|---|---:|---:|---:|
| Real | (127 log₂44 − 520)/42 | 1285769/155232 | 24406/2772 |
| Integer | (127 log₂44 − 520)/21 | 34721/2772 | 36784/2772 |

For the converse, distinct profiles have distinct integer sums.
For each state the mean absolute distance of these sums from
an integer center is bounded using the geometric series with
ratio 1/2. Integer answer errors squared dominate their absolute
values. Real answers use the conditional variance identity for
two independent prefixes in the same state, costing a factor two.
The checker verifies numerical inequalities in the bounds. It
does not enumerate encoders or certify optimality of the bins.

This is a finite operator comparison with table space and work
excluded. It does not measure frequency on a network or loss
against unquantized inputs. A retained wide copy, further reads,
different probe law or a different requested output changes the
question.

## Reproduction

[Python 3.12.16 program](https://github.com/Vokerlee/tensor-inference-experiments/blob/35cd92613f4c6babfae719bfba650376cb5b1bef/scripts/check_activation_profile.py)
and [hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51741701821)
use the standard library only.

```sh
python3 -B scripts/check_activation_profile.py --output /tmp/profile.json
cmp /tmp/profile.json reports/statistics/2026-12-25-activation-profile/result.json
```
