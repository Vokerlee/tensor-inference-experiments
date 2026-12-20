# The exact sibling contract can change the best P/V packet format

The [packet selector](../2026-12-20-attention-window-packets/README.md)
prices 256-byte transfers using the certified 1/64 signed output
budget on 48 archived attention rows. The
[ConvNeXt receiver-family comparison](../2026-12-20-gradient-receiver-certificate/README.md)
shows why contracts for later readers also matter. This experiment
changes only the late consumer's requirement and evaluates the same
P/V arithmetic and candidate window masks.

## Transport and numerical contracts

Source windows have up to four K64 blocks. A wide block transmits
the original FP32 values in a padded 256-byte packet. A narrow
run shares a compatible E4M3FN scale with four bytes of metadata.
The original probabilities and narrow approximations are those
of the predecessor. Signed prefix enclosures are recomputed
from the archive and each selected mask is checked against an
independent reference value product at the original tolerance.

The new graph gives each row a P/V receiver and an optional later
sibling. One shared link is available to deliver the data to
the consuming side. A wide packet contains both the P/V operand
and the exact data for any later sibling. A narrow packet remains
a permissible P/V operand, and its original values require a
literal wide companion when they will be needed downstream.
Both formats can reserve the same resident storage for the exact
payload. The link closes for this row after its P/V delivery and
its commitments for the late reader. There is no post-deadline
reread or replacement for literal exact blocks in this model.

The tested contracts are P/V alone, an exact mass per K256
window, exact values at the even K64 indices known in advance,
all original values, and an exact even-or-odd request known only
after transport. A mass-only sibling receives the exact original
sum of nonnegative probability units at the common public dyadic
exponent. For a window with any narrow block, the input supplies
the sum in a separate aligned integer field. An all-wide window
can calculate it from the resident original packets. These are
declared consuming operations, with no claim about the order of
a native floating-point reduction. The unannounced even-or-odd
case must preserve the union of possible exact reads at the cut.

## Comparison

Reproduce previous causal and best per-row packet costs without
the added sibling. Compare with fixed wide, an exact search of
the best single mask shared by the four recorded rows of each
head, a causal window chooser with the same signed limits, and
an offline per-row optimum that can vary masks. The common mask
uses the finite judged set as a static control. Its historical
observations do not prove safety for unseen rows. The causal
chooser chooses by current window state and the declared late
contract. All candidates use the same path and window widths.
Exact collateral copies are charged on the same link.

The cost is serialized transport bytes. It omits compute,
observation and bank costs, giving a transport-only ceiling.
For a full or unannounced covering exact reader, the entire
literal wide inventory is mandatory even if P/V accepts all
narrow blocks. Any narrow packet is an additional transfer, so
the compiler can exclude it for a strict traffic win without a
timing simulation under this transport contract. Known partial
support or an exact aggregate need only the declared blocks or
summary. Neither changes the P/V error comparison.

## Results

All selected masks pass the same original signed receiver test
and independent product replay. Previous P/V-only packet costs
are reproduced row by row. Totals across the same 48 archived
rows have no timing interpretation.

| Late contract | Fixed wide, B | One common mask per head, B | Causal, B | Per-row optimum, B |
| --- | ---: | ---: | ---: | ---: |
| No sibling requirement | 135,168 | 93,440 | 74,400 | 73,352 |
| Exact original mass per window | 135,168 | 93,792 | 75,072 | 73,976 |
| Known even blocks exact | 135,168 | 123,072 | 116,520 | 116,268 |
| Every block exact | 135,168 | 135,168 | 135,168 | 135,168 |
| Even or odd requests after the delivery cut | 135,168 | 135,168 | 135,168 | 135,168 |

The exact window mass costs 672 additional bytes for the causal
policy compared with P/V alone. Its exact encoding needs four
or eight bytes per window on these rows. There is a per-row
traffic saving on the same 44 of 48 rows with the mass contract
as with P/V alone. With known even-block support the causal
policy still saves 18,648 B overall and improves on 33 rows.
At a hypothetical serialized 256 B/tick transfer rate, this
last margin is about 73 aggregate ticks of service, before paying
other work. A late choice between the two supports removes this
transport margin even though the required exact block count per
outcome can be small. For arbitrary exact values the exhaustive
per-row search ties the fixed-wide route. Within a shared-link
literal-packet implementation the wide choice follows before
running the observer.

This extends the earlier receiver distinction to a captured
matrix input and packet selection. The numerical guarantee for
one product cannot determine which data may disappear. A
compiler can export an exact summary for a consumer that requests
only that summary, or use early knowledge of the exact support.
When exact requests are disclosed after the cut, the data path
would have to support a timely reread, reversible reconstruction
or multiple delivery routes to change this comparison. The
experiment does not evaluate these possible alternatives.

## Reproduction

[Hosted CPU run 50567232227](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50567232227)
produced [result.json](result.json) using the
[input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/attention-receiver-contract-20261220).

```sh
python3 scripts/compare_attention_receiver_contract.py --output /tmp/attention-receiver-contract.json
```
