# Receiver-specific precision choices in scheduled hardware convolution

The experiment takes the [audited native convolution error prefixes](../2026-12-16-conv-receiver-energy/README.md)
for 8-bit activations and a tolerance of 1 / 64 of the common
reference amplitude. It uses the first four captured tiles in
each of two cohorts, signed LTX-128/9 and positive SANA/4, with
the same frozen synthetic filters and source activations.
The assembled numerical plans are replayed under the
[existing shared-link event model](../2026-12-16-conv-credit-cycle-bound/README.md).
The three paths are banked implicit im2col, external-inverse
Winograd and local-inverse Winograd.

The experiment compares four fixed policies per receiver.

- Wide uses two K128 issues for each logical K256 packet.
- Certified uses one K256 issue for each packet allowed by the
  archived receiving bound. It models free access to the decision.
- Charged uses the same precision mask and charges one model tick
  per candidate packet on a serial observer after raw acquisition
  or Winograd input preparation and before the required decisions.
- Realized uses the archived realized error as an offline oracle.

The certified and realized plans select the longest passing
prefix in the archived numerical order. They are compiled into
the existing raster/site-first physical issue order. An allowed
packet still pays a converter launch and commit with finite
staging credits. In this exact-lattice diagnostic, rearranging
the chosen packet set does not change the recorded output
rounding perturbation.

Every path uses the same downstream vector receiver for a
given comparison. This stage reserves four FP32 spatial vectors
at intake. Its two reservations are separate from the matrix
result arena. An ordinary ReLU consumes the spatial vectors
individually; horizontal contrast waits for each adjacent pair
and produces two vectors. Both use a shared downstream vector
server at two ticks per operation. The original matrix-side
result, source and link credit rules remain in force. The
protocol sweeps two stage-rate profiles, two result capacities
and two lending calendars.

A relaxed periodic cycle witness and the total shared-link work
give lower bounds. A verified repeating schedule under the
discrete lending arbiter gives an upper bound. Strict rankings
compare one policy's upper bound with the other's lower bound.
The charged timing is a sensitivity model and has no access to
unknown reference preactivations in a deployed device. The
archived ReLU guarantee supplies those values as diagnostic
context. Neither charged nor certified timing validates a
runtime implementation of the decision.

## Throughput results

The audit verifies all 384 repeating schedules from 192 graphs.
The following counts compare the charged policy with the wide
policy at the same receiver and path. Each cell covers 16
settings across the cohorts, rates, capacities and calendars.

| Receiver | Path | Strictly faster | Proven equal | Unresolved |
| --- | --- | ---: | ---: | ---: |
| ReLU | Implicit im2col | 12 | 4 | 0 |
| ReLU | External inverse | 6 | 8 | 2 |
| ReLU | Local inverse | 8 | 8 | 0 |
| Contrast | Implicit im2col | 16 | 0 | 0 |
| Contrast | External inverse | 0 | 0 | 16 |
| Contrast | Local inverse | 16 | 0 | 0 |

The free certified policy has the same counts in this comparison.
With external inverse and horizontal contrast, the realized-error
oracle instead certifies a faster period in 11 settings. This
identifies opportunities inaccessible to the tested numerical
certificate and schedule combination. Both Winograd placements
have a certified throughput advantage over implicit im2col in
all matched cases of this grid. Comparing the two Winograd
placements under the charged policy, external inverse strictly
wins in five ReLU settings and seven contrast settings. The
remaining placement intervals overlap.

For positive SANA/4 with the faster conversion profile, a
10,240-byte result arena and the FFFFR calendar, external
Winograd has a wide period of 552 model ticks per four tiles
for either receiver. The charged ReLU policy narrows 55 of 64
packets and attains a certified interval of [436, 470]. The
charged contrast policy narrows six packets and gives [540, 552].
The realized-error oracle can narrow all 64 packets for either
receiver and gives [416, 460]. Thus the measured gap between
known accuracy and certified performance depends on the receiver
even with identical convolution and memory resources.

### More admitted narrow packets can give a longer period

For positive SANA/4 with the slower converter, implicit im2col
and the contrast receiver, the realized-error oracle admits
all 144 packets over four tiles. It uses 144 matrix issues and
has an exact period of 1,152 model ticks. Wide requires 288
issues and has the same exact period. The charged certified
policy narrows 22 packets, uses 266 matrix issues and has a
period between 1,124 and 1,125 ticks for FFFFR, or between
1,124 and 1,128 ticks for FR. Both capacity settings exhibit
this strict reversal. The critical cycle involves the converter
for the two narrow policies. Fewer matrix issues can expose
more work at a resource already governing the period.
The oracle optimizes numerical prefix length; the scheduling
comparison needs to evaluate feasible shorter prefixes as well.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49804700110)
checks receiver eligibility, native issue counts, leases, replay
under lending, and 384,624 periodic dependency inequalities.
The [archive index](index.json) binds the implementation,
inputs and results. The periods are in abstract model ticks.
Physical runtime, energy, and full-network accuracy are
outside the experiment.
