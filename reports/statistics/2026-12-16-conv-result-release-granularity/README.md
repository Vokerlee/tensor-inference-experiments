# Result-memory release granularity in matched hardware convolution

Replay the [buffered convolution cohorts](../2026-12-16-conv-cohort-service)
using their copied-window independent and shared im2col masks and
their Winograd F(2,3) prefix. The INT8 masks satisfy the same ordinary
ReLU tolerance of 1/64 on the captured tiles and declared weight
families. The cohort has four ordered tiles, two input slots and
the original warm source reads, converter, array, return and vector
services. Compare the fastest direct-only sequence, the uniform
Winograd sequence and the fastest sequence containing both paths.

The baseline reserves 2,048 result bytes for a direct tile and
10,240 for Winograd from the first matrix issue through the last
vector output. The site-level alternative admits each direct site
with 512 bytes and frees it at that site's vector output. The
phased Winograd alternative charges the same 10,240 bytes at
admission, releases 8,192 intermediate bytes at inverse completion,
and frees each of four restored spatial vectors as it is consumed.
The result cut lies before an external inverse. These are allocation
and release contracts over the same arithmetic and service traces.
Extra descriptors, alignment, bank placement and dynamic allocation
service are outside the model.

## Results

Each layout uses the same 96 combinations of 16 four-tile cohorts,
two service regimes and three result capacities (10,240, 11,264,
20,480 bytes). An earlier time is measured against the whole-tile
reservation in the same combination.

| Allocation and release | Direct-only earlier | Winograd-only earlier | Mixed earlier | Overall optimum earlier | Mixed strictly beats both single-path options |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole tile | 0 | 0 | 0 | 0 | 8 |
| Direct sites | 0 | 0 | 32 | 7 | 11 |
| Phased Winograd | 0 | 32 | 37 | 33 | 8 |
| Both refinements | 0 | 32 | 37 | 33 | 9 |

The faster single-path family stays the same in all 96 combinations.
Winograd leads in 88 and direct in eight. Releasing direct sites
individually helps mixed schedules although none of the direct-only
optima improves. At 11,264 bytes a full Winograd reservation leaves
1,024 bytes. One direct site can fit in that space and a full direct
tile cannot. In one LTX-256 positive-filter cohort the best mixed
sequence drops from 388 to 356 model slots, while the direct-only
optimum stays at 389. The faster mixed sequence uses independent
im2col, Winograd, shared im2col and Winograd in that order. In a
separate LTX-128 cohort the phased policy reduces uniform Winograd
from 239 to 233 slots at the same capacity. No overall optimum
changes at 20,480 bytes.

The independent checker constructs a precedence graph for each
sequence and adds capacity edges from ordered releases before each
reservation. It verifies all 14,016 distinct sequences, confirms
that every reported sequence respects capacity, and reproduces the
original compact whole-tile timing. Byte and timing values are
model results. The experiment reuses independent source tiles, and
does not measure physical hardware time, energy or cross-tile source
reuse.

The [verification record](index.json) binds frozen source and retained
records to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49743491698).
