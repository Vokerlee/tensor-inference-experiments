# Byte thresholds for a certified early panel write

This experiment asks whether one ready panel may be committed into the
retained result buffer before its first consumer. One panel's actual
encoded size can be certified at admission. Every other unwritten
panel retains a 256-byte BF16 bound. The numerical policy, source
rows and consumer controls come from the [prior last-use study](../2026-12-16-receiver-last-use-capacity)
and the same archived absolute post-SiLU RMS tolerance of 1/32.

For each legal consumer order, writing \(w\) bytes early adds \(w\)
to the original live-payload profile before the allocation's first
reader. From its first through its last reader, it replaces the
original 256-byte bound with \(w\). After its last reader it changes
nothing. This yields a single maximum safe size over all orders.
The implementation evaluates it with a bottleneck program over
precedence-closed sets of finished consumers. An independent checker
substitutes both sides of each claimed threshold and enumerates legal
consumer orders. It also checks the inversion on 4,032 small event
controls against exhaustive individual writes and releases.

## Results

The grid comprises 120 four-row cohorts, aligned, lagged and reverse
reading branches, three initial preload layouts, whole or split row
storage and four capacity offsets from the minimum before the
proposed write. Every setting tests the next unwritten panel in each
of its four rows independently. The 8,640 settings therefore
contain 34,560 proposed single writes.

| Capacity relative to the baseline guarantee | Proposals | Admitted with width information only | Also fit copying from 256-byte scratch | Also fit copying from 512-byte scratch |
| --- | ---: | ---: | ---: | ---: |
| 127 bytes below | 8,640 | 3,428 | 2,956 | 2,956 |
| At baseline | 8,640 | 0 | 0 | 0 |
| 64 bytes above | 8,640 | 0 | 0 | 0 |
| 128 bytes above | 8,640 | 742 | 742 | 378 |

The last three columns count proposals whose archived size is safe
and whose 256-byte upper bound is unsafe. The scratch columns
require both the staged raw panel and copied encoded panel to fit
at commitment. Below baseline the initial state has no worst-width
guarantee; the reported admissions restore it by committing a
certified shorter panel. At and just above baseline no remaining
discretionary admission passes with the tested size menu of 65,
129 and 256 bytes. This is a grid observation.

In a four-row aligned LTX-128 call 0 identity case with six panels
already stored in each row, 3,096 bytes are occupied. At capacity
3,225 bytes a 129-byte commit fits exactly and restores a completion
guarantee. Both raw scratch sizes exceed the remaining 129 bytes
even before the copy. In another LTX-128 identity case in call 9
the initial state has a wide guarantee. At capacity 2,956 bytes
with 1,036 bytes already occupied, the early-write threshold is
128 bytes. Its certified 65-byte panel fits even with 512 bytes
of scratch, and a 256-byte write would violate a later completion
constraint.

This comparison uses assumed width certificates and a serial
copy-and-free transition. It does not measure observer service,
encoding time, physical bank traffic, alignment, energy, or how
often these preload states occur in deployed inference.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49739446393).
