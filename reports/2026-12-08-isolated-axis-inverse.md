# Isolated-coordinate inverse: executed arithmetic, storage and full-model gates

The earlier [three-plus-one source grid](2026-12-08-three-plus-one-sources.md)
now has two executed streaming inverses and complete cropped-decoder tests.
It is a working numerical component. Its additional benefit over strong current
range controls is modest and depends on how copies, signs and storage are paid.
No accelerator energy or speedup has been established.

## Two retirement schedules with different costs

For one F2 inverse column let P0..P3 be existing symmetric-INT8 dot returns.
The vertical outputs are P0+P1+P2 and P1-P2-P3. Prepared weight scale beta is
common to all four coordinates. The isolated coordinate retains alpha_o; the
other three share alpha_s. Current source ranges choose the grid; no product
or output error informs that choice.

The six-plane schedule scales the isolated product with `(P_o*alpha_o)*beta`
and immediately scatters it to affected spatial outputs. It retains two raw
remaining-coordinate partial planes and four spatial planes. At column completion
it forms `sigma=alpha_s*beta` once and scales the two live raw outputs. For dense
support this costs five multiplications: two for the isolated product, one for
sigma and two for its applications. Independent scaling costs eight. This
schedule needs additional spatial additions and changes FP32 association.

The seven-plane schedule retains the isolated product until column completion.
It scales the two remaining-coordinate partials by alpha_s and the isolated
product by alpha_o, merges their signed contributions, then scales both complete
vertical outputs by beta. This also costs five multiplications with dense
support, retains the original inverse-add count, and adds a plane/copy traffic.
It does not need the combined scale product in split mode.

Full sharing uses three multiplications for two live outputs. Partial support
has different counts; structural zero omission is also applied to the baseline.
Leading negative assignments use one FP32 subtraction from zero, preserving
positive zero without a separate zero scan. Sign operations are counted. The
combined-scale path falls back on zero/overflow scale products and includes
failed formation in its count. No such exception occurs in the measured inputs.

The underlying exact integer-prefix bound is the existing digital arithmetic
contract `3*127^2*256 < 2^24`. It is not assumed for analog/ADC products. Applying
scales still changes floating association. Six/seven planes describe retained
numerical state, not a physical bank allocator, port schedule or latency proof.

## Frozen operators: reuse each returned product, preserve all controls

Each axis covers the same 48 frozen operators, two previous captured inputs,
nine grid policies and three inverse layouts. Each grid evaluates CPU INT8
products once; identical returns feed all three collectors. There is no extra
matrix multiplication for a runtime decision. The independent-weight coordinate
baseline remains an earlier separate comparison: this experiment uses the same
coarse prepared-weight axis for every grid.

The weight-axis OFF and full-sharing early baselines replay their historical
outputs exactly for every operator. Replacing leading negation plus zero
canonicalization with a single subtraction replays all 48x9x3 recorded outputs,
metrics and counters exactly. On the first full decoder campaign, all eight
common policies also replay exactly after that implementation improvement.

| Policy | Relative L2, row / column, six planes | Relative L2, row / column, seven planes |
|---|---|---|
| Weight-axis OFF |0.01895362 /0.01927121|0.01895362 /0.01927121|
| Fixed isolated index 1 |0.01898593 /0.01932027|0.01898593 /0.01932027|
| Current largest-range isolation |0.01898401 /0.01931755|0.01898401 /0.01931755|
| Full / isolate / independent, R2 |0.01896314 /0.01928215|0.01896314 /0.01928215|
| Full / isolate / independent, R4 |0.01900820 /0.01934424|0.01900820 /0.01934424|

For fixed index 1, multiplications fall from 56,786,944 to 39,239,680 across
these operators: 30.90%, rather than applying the dense 37.5% reduction to every
row. Existing structural zeros already help the baseline. Six-plane additions
increase from 43,417,600 to 50,266,112; seven-plane additions stay 43,417,600,
but assignments increase from 20,217,856 to 28,065,792. Both layouts introduce
7,847,936 leading sign operations. Counting only saved multiplications is
therefore insufficient.

Additional arithmetic norms relative to same-grid early scaling are about
4e-8..9e-8 across the new split controls. They change hundreds of BF16 stores.
This remains local operator evidence; [the earlier full-decoder diagnostic](2026-12-08-axis-decoder.md)
already shows why tiny local arithmetic norms are not whole-network guarantees.

## Complete decoder: scope and conditional frontier

Both axes run the complete decoder at128px on one existing 4x4 latent crop.
Twelve ordinary convolutions are modified, covering 50.4724% of dense3x3 MACs
in that decode, not total model energy or compute. Two native repetitions match
the historical reference exactly in each campaign. Current source grids evolve
with each policy's propagated inputs; the two layouts are not assumed to retain
the same decisions throughout a changed network.

| Policy | Main planes | Pixel PSNR, row / column (dB) |
|---|---:|---|
| Earlier R4 common-scale guard |6|55.89179 /55.96517|
| Fixed isolated index 1, early scaling |6|56.18916 /56.07395|
| Fixed isolated index 1, spatial retirement |6|56.20981 /56.09666|
| Fixed isolated index 1, vertical retirement |7|56.15481 /55.94605|
| Current largest-range isolation, spatial |6|56.23948 /56.09419|
| Current largest-range isolation, vertical |7|56.23240 /56.04904|
| New R4 hybrid, spatial retirement |6|56.10229 /56.05746|
| New R4 hybrid, vertical retirement |7|56.02914 /56.05787|

The current isolated index is slightly better than fixed index1 in the row
campaign and slightly worse in the column campaign. The earlier source-only
increment of0.24–0.35% SSE does not establish a general advantage for dynamic
index selection. All four fixed isolated indices are retained in the frozen
study; the complete-model comparison includes fixed index1 as a strong control.

An independent auditor imports no selector, quantizer, decoder or product
provider. Under explicitly checked dense support and normal scales, it rebuilds
scale/add/copy/sign counts from current mode/index headers and geometry. It
checks complete nonduplicated region/K coverage. It compares all20 policies
per axis, including earlier independent-coordinate, fixed-group and current
range controls. Tests cover malformed headers, opposing resource rankings and
the fact that charging copies/signs can change the observed frontier.

For example, define an action proxy as scale multiplications + inverse additions
+ assignments + leading sign operations, giving each scalar action unit price.
The new seven-plane R4 hybrid uses 169,315,328 actions for row and158,500,864 for
column, versus173,776,384 and160,310,784 for the earlier R4 guard. Those are
reductions of2.57% and1.13%, with slightly improved native-crop fidelity above.
With zero copy/sign price, the apparent reductions grow to9.66% and4.29%.
All four price combinations and both raw-L2/pixel-MSE frontiers are preserved.
This is a conditional operation comparison on one crop, not measured energy,
statistical superiority or a deployed quality-aware selector.

At M64/N128 the retained main planes occupy196,608B or229,376B, a16.67% increase.
Metadata and a512B scale scratch vector are separate. A real larger cohort may
be constrained by arguments, results, weights or ports; it cannot assume this
extra plane is free. Current observer, encoding, retention, metadata and source/
weight traffic are outside the action proxy. Every policy still has393,216
modeled array issue vectors and fixed FP32 returns. This mechanism alone does
not reduce their payload or prove a useful whole-accelerator energy saving.

## Reproduction and retained evidence

`probe_isolated_axis_receiver.py` consumes the existing frontend work report and
the archived historical row/column receiver report, with `--axis` and a new
`--output` directory. No checkpoint is downloaded. `probe_cpu_sana_axis_sharing.py`
accepts cases such as `isolated-fixed1-early`, `isolated-top-spatial` and
`isolated-r4-vertical`, preserving its historical native gates and scope arguments.
The old default six cases remain unchanged.

`audit_isolated_decoder_work.py --reports ... --output ...` compares the old
complete-decoder/fixed-group archives and the two new complete-decoder reports.
The auditor accepts compressed historical JSON and relative local paths. It
checks action counts from headers, not numerical outputs from fingerprints.

[Twelve immutable statistical payloads](statistics/2026-12-08-isolated-axis-inverse/README.md)
retain three frozen campaigns, three full-decoder campaigns/current headers,
the independent frontier audit, exact replay verification and host resources.
The regression suite passes697 tests. Successful jobs have zero OOM events
under3GiB/no swap; two corrected Python validation failures are recorded explicitly.
No model, new capture, image or output-tensor file is added.

Existing [group-wise learned-scale Winograd](https://arxiv.org/abs/2412.19867v2)
already covers live group scales and output-transform range balancing. Generic
outlier separation, scale factoring and transform scheduling are established
ideas. These results validate an implementation/tradeoff component; they do not
yet establish a novel PhD contribution or select the main research topic.
