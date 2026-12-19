# Last read and the best static schedule

## Predictions fixed before execution

[The fixed-calendar replay](../2026-12-19-inverse-pair-reuse/README.md)
removes a named working-to-reader copy. Test a smaller separate pool on that
same calendar before crediting in-place storage with a timing advantage.
Track every interval from handoff write through the end of vector service.
The peak number of overlapping intervals determines the queue depth for
an unchanged FIFO calendar under unrestricted access.

Separately, test [early release with a shared service](../2026-12-18-receiver-credit-ownership/README.md)
with free static scheduling on a small constructed DAG. The normalization
reads its two inputs in its first tick and holds the vector unit for five.
A two-tick update into one of its input addresses enables a five-tick GEMM.
A one-tick join consumes the outputs of normalization and GEMM.
The prediction is that early release changes the best possible finish on
independent units, and leaves it unchanged on a shared unit. A branch
which reads the original address at tick three should postpone reuse.
Compare with the same branch reading a charged snapshot and with an extra
slot for the update. These are structural counterfactuals without model
weights or calibrated bank latencies.
