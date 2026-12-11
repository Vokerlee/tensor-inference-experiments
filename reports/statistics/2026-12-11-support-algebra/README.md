# Hosted support-algebra evidence

The complete small producer report, independent audit output, hosted job log
and runner receipt are retained without model weights, captures or CI artifacts.
The job log is gzip-compressed without changing its original bytes; the manifest
records both archive and decompressed identities. Other payloads are bound by
byte length and SHA-256. These are
records of the hosted run, not a local numerical replay.

Source commit `c2f20a5aeda2e534980efca8a632d6d28635e772` remains reachable through
immutable tag `snapshot/support-algebra-2026-12-11`. The report's three listed
`executed-source` snapshots are not duplicated here. For a local audit, place
`report.json` in a fresh directory under `results`, restore each listed script
from `scripts/<name>` at that commit into its `executed-source` directory, then
run `scripts/audit_quantization_support.py` on that results directory under the
applicable local resource limits. A fresh clone may need to fetch the tag.

The hosted replay checked those three snapshots and their available Git blobs.
It explicitly did not certify their transitive dependency closure. The run log
additionally records the imported file-evidence helpers, dependency pins,
Python/package versions and test results. NumPy was installed for the producer's
transitive digest-helper import; the independent auditor does not import it.

See the [result and scope](../../2026-12-11-support-algebra.md) and
[workflow contract](../../../docs/support-algebra-ci.md). Passing this component
is not a rounding-law, complete-fourth-moment, neural-quality or energy result.
