# Exact V reuse across consecutive query cohorts

The [paid V-projection comparison](../2026-12-20-attention-paid-value-source/README.md)
can omit a producer only after excluding every relevant reader.
The [original DINOv3 capture](../2026-12-04-attention-mass-transfer/README.md)
has four queries per head at each of two sizes of one image.
The retained projection audits contain projection outputs or
rounding controls, rather than a full normalized support trace
for this attention capture. This replay uses only the available
queries and tests how much their support changes under grouping.

## Exact support and placement

Split the four archived queries into consecutive two-query
execution cohorts, enumerating all six ordered choices of the
first two. The cohort execution order is a control and the
query identities remain the recorded ones. A K128 value panel
is needed if any query in the cohort has a nonzero FP32
probability on any of its keys. Compute the union of both
cohorts' supports and independently check the dense P/V product
against the result of reading just the union, with exact dyadic
arithmetic. For a first-cohort-only mask, look for a later
query with a changed exact output and record its coefficient
and exponent. Native floating-point summation is outside this check.

Fix the order of V consumption within each cohort. The first
cohort creates and consumes needed panels and may retain some
of them. The second cohort recovers any missing panel by
repeating its V projection from the original X. The replay
prices all live original V words between and within cohorts,
including the current working panel. Compare independent
projection, an offline minimum-work page assignment for the
known intersection, and a causal placement with no information
about the later mask. The causal choice reserves sufficient
room for a second cohort that might read every panel, then
retains the maximum number of first-cohort rows, with
lower panel indices as the fixed tie-breaker. It can discard
unneeded reservations once the second mask is known.

Test a one- and two-K128-panel raw V budget at 32,768 and
65,536 B. The all-support union projection is a lower bound
on work for the two groups. Attaining it does not guarantee a
shared schedule that meets the same two deadlines. Projecting
one row again repeats the six K64 issues of the earlier
384-wide FP32 source model (24 modeled issuer ticks) and
1,536 B of its X operand traffic in that implementation.
The figures isolate compulsory projection work. They do
not price QK, context switches, ports, overlapping groups
or the time at which the two masks become available.

## Results

| Capture and layer group | Ordered partitions | First-only mask changes a later exact output | Repeated rows at 32 KiB | Repeated rows at 64 KiB |
| --- | ---: | ---: | ---: | ---: |
| 256, first block | 36 | 14 | 0–256 | 0 |
| 512, first block | 36 | 24 | 0–128 | 0 |
| 256, later blocks | 396 | 0 | 261 | 128 |
| 512, later blocks | 396 | 2 | 1,024–1,029 | 768–896 |

There are 40 first-only omissions with a verified nonzero
exact output change across 864 ordered partitions. Of these,
38 occur in the first block. The two later exceptions are
also incompatible with an exact shared head-level mask:
the two cohorts together cover all nine panels.

On head (512, 0, 0), queries (0, 2) need panels 2 and 5,
while queries (1, 3) need panels 2 and 6. The V union needs
384 rows. With one 32 KiB panel, exact recovery for the later
group recomputes 128 rows, or 3,072 modeled issue ticks and
196,608 B of extra X reads. With 64 KiB the fixed credit rule
keeps panel 2 and reaches the union's 384 rows of projection
work. A different grouping, (0, 1) before (2, 3), has disjoint
supports on this same head and therefore needs no repeated
projection even at 32 KiB. It still cannot reuse the first
group's mask to cancel later producers.

At 32 KiB, the causal rule uses more rows than the
known-intersection oracle in 11 first-block partitions at 256
and 12 at 512, despite both using the same allowed memory.
At 64 KiB, the rule achieves the union's projection work
on all sampled first-block partitions. In the later 512 blocks
it still recomputes 768–896 rows and the known-intersection
oracle cannot reduce that work at the same cap. For those
cases earlier knowledge of the exact later mask cannot
compensate for insufficient storage.

The result bounds a per-cohort implementation and gives a
direct exact counterexample to extrapolating one group's
support to another. Training or deployment needs the whole
set of readers, independently captured inputs and the actual
issue order if it is to omit a shared V producer. That evidence
is outside this four-query archive.

## Reproduction

[Hosted replay 50691867065](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50691867065)
used Python 3.12.16 and produced the [record](result.json.gz),
stored with reproducible gzip packaging. The source protocol
checks each capture digest. The replay also checks the union
against the previous paid calendar on all its matched heads.

```sh
python3 scripts/check_attention_cohort_value_reuse.py --output /tmp/result.json
gzip -n -c /tmp/result.json > /tmp/result.json.gz
```
