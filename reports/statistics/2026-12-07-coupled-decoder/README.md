# Complete decoder range/carry comparison — 2026-12-07

Three seven-case cropped decoder probes and three independent saved-evidence
audits are preserved in [index.json](index.json). All final FP32 arrays, typed
current-range/degree row traces, logs, commands and an aggregate summary are
included in [evidence.json](evidence.json); repeated identical arrays are content
deduplicated. No checkpoint, full source activation or parent capture is copied.

Executed source: `56ef06edb862bf128ad4fb87d94cdbb8a82c11f0`. The pilot is128 px;
two prior development conditions use256 px. Each executes original, symmetric8,
zero-point8, adaptive9/S8 and the three predeclared coupled variants. Only six
ordinary C512 convolutions change, although the whole cropped decoder runs.

Audits check3096576 saved output words,10616832 logical receiver rows and
1769472 source-trace rows, including independently reconstructed coupled
selection/center/step decisions and weight-sum activity. They do not independently
execute the neural network or prove its quality for unseen conditions. Seventy
affected tests pass. Maximum numerical-process RSS is1448172 KiB under1800M,
no swap and two CPU cores. CPU duration is not target accelerator latency.

See the [result interpretation](../../2026-12-07-coupled-decoder.md). Both actual
encodings and all weak comparisons remain; proposed lazy visits are not an
executed streaming frontend. Physical ports, queue service, complete memory
residency and energy remain outside this numerical comparison.
