# Online Winograd retirement preserves output words with six retained planes

The known early inverse can consume one FP32 output vector at a time instead of
requiring the conservative twelve-plane result reservation. This is a stronger
baseline for every activation format, not a new Winograd principle or evidence
of energy improvement by itself.

For each K group and transformed column, process complete weight contexts in
coordinate order and all spatial rows within a context. After products p0,p1,p2,p3
arrive for one spatial row, maintain a=p0+p1+p2 and b=p1-p2-p3 in exactly the
previous FP32 association. Store p0 in a; add p1 to a and copy it to b; add p2 to a
and subtract it from b; finally subtract p3 from b and update the spatial output.
No row-wise weight-context switching is introduced.

Two vertical partial planes and four spatial planes require 24 M N bytes for
M windows and an N<=128 output panel. A caller-owned retired vector needs 4 N
bytes. At M256/N128 this is 786944 bytes before alignment and control reserves.
Copy operations, RMW bandwidth and bank ports remain real costs; fewer retained
planes do not establish that the receiver can sustain the array's output rate.

All 48 frozen SANA decoder operator cases pass: 4521984 final FP32 output words
and scalar addition counts match the old column-scatter baseline. There are
276480 retired vectors. This compares to the known early inverse, whose small
nonzero difference from historical late inversion was measured separately.
It does not claim identity with the original late arithmetic.

Products/scales use the shared established executor, exposed by a read-only
validation tap without additional matrix products. The new collector independently
implements the inverse graph. Nine collector tests cover both implementations;
seven combined receiver/online tests also validate immutable taps, N tails,
signed zero and order checking. Complete inputs and code/scale/product records
are bound to the previously independently audited frontend evidence.

The [complete evidence](statistics/2026-12-06-online-winograd-scatter/README.md)
retains all per-operator identities and successful bounded process state. All
panels coexist only for offline comparison. The logical N-outer schedule needs
one collector, one retired vector and separately charged source/weight buffers.

At clean public source 8bbc2739 with pinned old inputs available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_winograd_online_scatter.py --source results/raw-winograd-frontends-20261206/report.json --output results/online-winograd-scatter-20261206
```

Use a fresh destination and recorded limits. Next compare both six- and
twelve-plane reservations in complete-layer geometry. Source capacity, retained
weights, transform cache and general-memory streaming/spills still constrain
whether a larger cohort is useful. Neither local state nor host time is energy.
