# Coupled matrix implementation choices at vector joins

Each node chooses one of two finite matrix implementations. Its
reference is the same under either choice. The receiver exports the
node's vector and differences between selected coordinates from
neighboring nodes. A second receiver applies ReLU independently at
each node before taking those differences. Local squared error alone
gives independent decisions and serves as a control. The graph
receivers are diagnostic.

For an edge \((i,j)\), let \(r_i^a,r_j^b\) be the errors in their
selected coordinates for implementation labels \(a,b\). The squared
edge error \(Q(a,b)=\|r_i^a-r_j^b\|_2^2\) has mixed finite difference
\[
Q(0,0)+Q(1,1)-Q(1,0)-Q(0,1)
  =-2\langle r_i^1-r_i^0,r_j^1-r_j^0\rangle .
\]
Changing only one node's route therefore changes the error contribution
associated with its neighbors. The route differences in this
interaction are independent of the common reference. The unary error
and the normalization still require it.

## Structured minimization

Work counts dense K256/N128 issues per tile for convolution. The
optional adjacency price charges unequal labels by one quarter of
the larger per-tile count, rounded down with a minimum of one.
These quantities define an additive comparison model. The adjacency
charge represents a hypothetical local penalty. Time, memory
residence, pipeline backpressure, transfer energy, and actual weight
switches would require separate witnesses.

Multiplying receiver relative squared error by a nonnegative price
and adding modeled work produces a binary quadratic. A charge
\(s\) for adjacent unequal labels contributes (-2s) to their mixed
finite difference. For each nonzero pair term, the sign specifies
whether exactly one of its endpoint labels must be reversed to
make the cost submodular. If every cycle has an even number of
positive interactions, the relabeled problem reduces to a single
minimum cut. On conflict, the solver pins one conflicting endpoint
in each of its two states, folds incident edges into unary costs,
and repeats. It compares with complete enumeration for every scored
cohort as well as 320 synthetic controls. The pairwise graph-cut
criterion is established prior work. The replay applies it to the
joint arithmetic and switching costs. [Kolmogorov and Zabih](https://doi.org/10.1109/TPAMI.2004.1262177)

Changing the error price can change the sign graph. The exact
price partition uses rational zeros of the pair interactions and
checks the zero boundaries independently. A four-edge control gives
a regular interval, an interval requiring the branched solve, and
then another regular interval as price grows. LTX regions 3/0 and
5/0 exhibit the same type of re-entry with nonzero adjacency prices
and the joined receiver.

The endpoint-energy screen bounds each inner product by the product
of the endpoint norms. It then asks whether every signing allowed by
the separate edge intervals admits a relabeling. A cycle among
fixed-polarity edges can invalidate the condition. An edge that
allows both polarities also invalidates it when it lies on a cycle
of possible nonzero edges, because one assignment of its sign gives
a conflicting cycle. Conversely, if every such ambiguous edge is
a bridge and all fixed-polarity cycles are consistent, every
completion admits a cut. This assertion refers to existence of a
possibly different relabeling for each completion. An assigned
orientation may still require sign information on bridges. The replay
independently enumerates 250 small uncertainty boxes. The endpoint
energy of a route difference is supplied from archived results.
A deployment would need to obtain or bound it before issuing both
alternatives.

## Convolution and GEMM results

The convolution study reuses the [learned LTX output archive](../2026-12-02-ltx-encoded-convolution-controls)
for 232 regions from 45 calls. Each node is one complete spatial
\(2\times2\) output tile with all output channels. Eight tiles form a
\(2\times2\times2\) spatial-temporal grid, and the twelve receiver
edges take differences across shared tile boundaries. Labels select
implicit im2col or Winograd \(F(2,3)\), using the preserved FP32
results. Exact arithmetic on their common dyadic lattice verifies
the edge interaction formula and independently materializes three
label assignments per case.

| Receiver | Adjacency price | Hard budgets with lower work than the best fixed route | Hard budgets whose cheapest work is missed by the weighted sum |
| --- | --- | ---: | ---: |
| Local output only | — | 83 | 0 |
| Local and differences | Zero | 101 | 60 |
| Local and differences | Positive | 70 | 70 |
| ReLU local and differences | Zero | 92 | 61 |
| ReLU local and differences | Positive | 67 | 67 |

Each row checks five relative RMS budgets \(1/32,1/64,1/128,1/256,1/512\)
on 232 regions. The counts concern only decisions feasible both
with fixed routes and with mixed choices, except the last column
which counts hard-budget optima above the lower convex envelope.
The local-only control has one additional case where only the mixed
menu can meet the budget. At LTX call 12, region 0, with the joined
receiver, a relative RMS budget of \(1/256\) rejects all-Winograd at
0.4013%. All-im2col attains 0.2075% at modeled work 6,912. Selecting
im2col in two of the eight tiles attains 0.3711% at work 4,896,
including four adjacency charges of 216. No weighted sum of error
and work selects that point. The two-node exact control provides
the same phenomenon with work/squared-error pairs (\((2,26),(3,18),(4,0)\)).

For the joined and ReLU-joined LTX receivers with the two adjacency
prices, 4,315 of 4,640 weighted comparisons are single-cut instances.
The endpoint-energy screen proves universal cut-admissibility in
1,849. Of the 4,315 actually regular instances, 2,466 remain
unresolved by that screen. Up to eight cuts are used on a
conflicting instance in this replay. These are counts of the
declared price grid. The exact sign partitions additionally include
intervals outside that finite grid.

The GEMM transfer uses the [learned ConvNeXt V2 panel archive](../2026-12-17-learned-gemm-causal-scales)
and reconstructs each of the 48 full N128 rows in block-exponent and
lane-exponent W8 implementations. The recorded RMSNorm checks are
reproduced before composing the new diagnostic receiver. Each
group of eight sampled rows gets the same graph as the convolution
test. The rows are sampled positions, and the imposed edges do
not represent native model dependencies. Both exponent layouts
use three matrix issues per row. An additional cost control prices
them at three versus six units to expose the effect of unequal
nonmatrix costs. In that control, the joined receiver has seven
tested hard budgets whose optimum cannot be selected by a weighted
sum. With equal issue prices, none of the tested budgets has this
property. ReLU introduces parity conflicts in six of twelve joined
profiles per work model across the full error-price axis. The
joined profile before ReLU remains regular in all twelve for
each work model.

The replay uses prior output data or recomputes from fixed
observed activations and weights. It evaluates an offline
selection oracle. It does not evaluate a causal controller,
switch traffic on a device, live hardware latency, energy, or
end-to-end network quality. A linear receiving graph can extend
the pairwise calculation to more than two contributing nodes
by expanding the squared norm. A nonlinear operation after the
join can generate higher-order terms and lies outside that
model unless a common affine branch is known.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49990692608)
ran in 23.21 seconds with 181,036 kB maximum resident memory.
The [index](index.json) binds 75 files and all four hosted logs.
The successful snapshots agree on overlapping output fields.
