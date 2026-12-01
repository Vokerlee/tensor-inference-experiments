# Runtime setup-budget replay: vtest

Two complete Wan decoder replays retain A8/W7 encoded arithmetic while accepting a five-product K/N mode only when saved vector issues exceed the supplied budget of 128. M256 and M1024 are software batching choices, not physical array dimensions. All full raw and image arrays are byte-identical to matched original A8 controls; the independent audit checks all 90 calls in each replay.

The capacity scenario charges one extra 32768-byte weight plane per selected M/K/N group and 256 bytes per saved LHS vector. Net savings are 756,106,752 and 1,717,272,576 bytes at M256 and M1024. This excludes observer, transform, queue, bank, setup-cycle and output-routing costs. The oracle prepares all weights; selected-plane counts are not measured fetches. This is neither energy nor hardware speed.

See setup-capacity.csv, the independent audit/ tables, compressed reports, complete output arrays and execution logs. File manifests preserve every archived object; source revisions are recorded in each report. Reproduce the audit with scripts/report_temporal_paths.py, the original raw-source and native-capture archives.
