# The first-corner deadline and a shared inverse-bank update

Keep the original [13-tick paired calendar](../2026-12-21-paired-winograd-tile/README.md).
Delay each paired return by one abstract tick and keep the singleton
latency unchanged. This check annotates each request with its full
corner address, update sign and originating form.

The first corner uses nine planes. For each plane a signed sum of
at most four raw impulse channels changes only that plane by eight
scaled units, with the filters fixed. The difference preserves all
step-two and step-four rounding phase residues. Covering the nine
necessary planes with at most two per return needs five forms.
Without a merger, those five returns need all five possible write
ticks from three through seven. A positive effective delay on any of
those five makes the deadline infeasible under any issue permutation.

The calendar produces exactly two conflicts. At tick seven, each
upper corner receives the same signed combination of the delayed
vertical result and the singleton. A single shared vector addition
can feed both banks. With same-tick visibility and addition, the
first corner stays at tick seven and the remaining clocks change
from 12, 14 and 14 to 13, 15 and 15. The output phase stays at
tick 26. Six periods verified that the two output tile buffers
suffice under the same sixteen outgoing half-slots per period.

Four constructed C128/N128 tiles were checked with two rounding
steps each. The merger and the completed tiles match independent
rounding of each transformed plane followed by exact accumulation.
The experiment assumes both return vectors are available to the
inverse and the addition completes before the same-tick writes.
It does not establish those assumptions on a physical accelerator.

```sh
python3 -B scripts/check_winograd_inverse_merge.py --output /tmp/winograd-inverse-merge.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50836684035)
at `4c85f3c216005a3b4b1ba8ba2f1fd8df343dce2a` produced
[result.json](result.json). The restored payload matched the logged SHA256.
