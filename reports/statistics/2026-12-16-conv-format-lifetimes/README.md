# Feeder residence and regeneration for archived im2col decisions

This experiment holds the certified [independent-window and
shared-source optimum masks](../2026-12-16-conv-independent-window-optimum)
fixed. The direct im2col trace has four output sites, nine taps
per site, sixteen unique 256-lane source vectors and 36 copy uses.
The two masks use the same archived activation, synthetic filters,
tolerance and conditional K128/K256 issue convention.

A wide record occupies 512 bytes. A narrow record occupies 128
bytes for INT4 or 256 bytes for INT8, plus a two-byte supplied scale.
The wide source is read once and can be dropped irrevocably. When
both formats are requested, wide stays until the last wide request.
If more narrow requests follow, the live representation can be
demoted once at that boundary. Before the last wide request, a
converted copy can be passed directly to a narrow request,
regenerated later from the wide record, or retained across the
gap between uses. Each such retention saves one conversion.

We count persistent state at cuts between atomic copy requests
under site-major (one window at a time) and tap-major (one tap
across the windows) orders. The eager condition acquires all
sixteen sources before the first request. The first-use condition
acquires each at its first request with predefined decisions.
The producer chooses the maximum number of retained intervals
at the smallest common persistent capacity for the two masks, then
with one and two extra narrow records. The verifier reconstructs
each residency, checks capacity and excludes an improving
negative cycle in the residual interval circulation. It also
checks the model against a state enumerator on 704 small cases.

## Results

In all 394 of 1,024 receiver/tolerance settings in which the
archived independent mask saves issues, that mask requires more
full-vector conversions than the archived shared mask under
each tested trace and capacity. This is a result for the chosen
matrix-issue-optimal masks. No joint optimization over issue
count, mask selection and feeder work is implied. Another 42
settings tie on issues and the selected independent mask requires
more conversions. A tie can therefore require explicit service
optimization before choosing the mask.

For INT8 and ordinary ReLU at tolerance 1/64 over 64 pairs,
the independent masks use 3,660 matrix issues and the shared
masks use 3,828. The conversion and source residency comparison
at the smallest common capacity per paired case is:

| Order and acquisition | Independent conversions | Shared conversions | Largest compulsory source peak across these cases |
| --- | ---: | ---: | ---: |
| Site-major, eager | 512 | 373 | 8,192 B |
| Site-major, first-use | 520 | 373 | 4,096 B |
| Tap-major, eager | 498 | 373 | 8,192 B |
| Tap-major, first-use | 512 | 373 | 2,560 B |

Two extra narrow records reduce the independent count to 498 in
every tested order/acquisition combination. The shared count
remains 373. The largest extra-conversion witness at the minimal
common capacity is SANA positive-filter INT8 ReLU 1/32 with
site-major first-use acquisition. The masks have the same
compulsory peak of 3,588 bytes. The independent mask saves eight
issues and requires 14 conversions instead of two.

The source peak in the table is a maximum over the compulsory
source vectors, excluding the optional cache above that capacity,
general memory and matrix state. The conversion count assumes
availability of the scale. It does not charge new range
measurements, conversion throughput, temporary storage, banks,
resident partial sums, tap-major format switching or decision
latency. First-use acquisition is a modeled release rule,
with no proof that a physical banked feeder can implement its
trace. The same issue and conversion counts can yield different
latency under different overlap and port conditions. The
energy comparison additionally needs per-issue, per-conversion
and feeder-access costs.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49727632578)
audited 128 archived cases and all 4,096 combinations of
receiver/budget, acquisition condition and order, with
two policies and three common capacities in each. See the
[archive index](index.json) for source and log provenance.
