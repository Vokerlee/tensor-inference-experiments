# Static cost admission before A6 probing

[Index](index.json), [evidence](evidence.json) and the verbatim `source` helper
preserve all policies from the stronger admission calculation. Its parent is
the hash-bound [pooled A6 probe campaign](../2026-12-08-partial-product-probes/README.md).

Only K256 saves capacity after a 32-byte-aligned A6 body and two-byte sum.
K64 remains A8 without new tags or probing. All 76 cases satisfy the independently
checked identities: saving `62*selected_rows - 20` bytes, four correction vector
operations and 1,024 uncached coefficient bytes per selected row. The latter is
not a finite-cache miss count. The pooled mode sidecar remains optimistic.

[Interpretation](../../2026-12-08-partial-product-probes.md#stronger-static-cost-admission).
