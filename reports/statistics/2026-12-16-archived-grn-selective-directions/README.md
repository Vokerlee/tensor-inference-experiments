# Certificate-guided directional acquisition

This replay reads the audited GRN/FC2 directional certificates with
16-bit projection rows. For each of nine cohorts, compare acquiring
all directions up to a fixed rank cap with two early stopping policies.
The zero-rank screen runs the capped calculation only if initial
lower and upper bounds give different affordable counts. The guided
policy reveals subsequent directions for one row at a time, stopping
when upper certificates already support the maximum achievable issue
savings at the declared cap.

Both policies know the cohort's relative error budget and each row's
squared input residual norm initially. The current rank gives an upper
bound on the eventual capped certificate score. To lower bound that
score, subtract the maximum possible improvement due to the drop in
the unobserved spectral tail, or use the capped tail times the input
error energy, whichever gives the higher bound. The lower endpoint
bounds the future certificate score under this observer. It need not
lower bound the true output error. Sorting row intervals bounds the
affordable count; when lower and upper counts coincide the current
upper certificates already witness that count. Each additional rank
counts one acquired scalar direction per row.

## Shared results with one reference coordinate

| Tolerance | Rank cap | Fixed-rank queries | Zero-rank screen | Guided queries | Saved issues for each policy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1/32 | 4 | 144 | 64 | 30 | 19 |
| 1/64 | 1 | 36 | 16 | 7 | 7 |
| 1/64 | 4 | 144 | 64 | 30 | 10 |
| 1/64 | 8 | 288 | 128 | 99 | 13 |
| 1/96 | 8 | 288 | 128 | 29 | 6 |
| 1/128 | 4 | 144 | 32 | 6 | 2 |
| 1/128 | 8 | 288 | 64 | 6 | 2 |
| 1/384 | 64 | 2304 | 512 | 97 | 0 |

At 1/64 and cap four, acquisition falls from 36,864 to 7,680
directional scalar multiplications across the 36 rows and preserves
ten saved issues. These calculations exclude the common residual
squares, reference projections and reductions. At 1/384 and cap 64,
the guided policy still spends 97 directions to certify zero savings.
An observation budget therefore remains relevant even when the policy
preserves the maximal count at its stated cap.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49769790624)
independently enumerates all feasible subsets in 1,008 cohort controls
and verifies 2,016 selective policy traces. The [archive](index.json)
links all evidence to the preceding exact and directional controls.
The simulation exposes a saved direction only after the policy
requests it. It counts observation work at a common numerical decision
point. It does not model buffering the four rows, their arrival times,
an observer's throughput, matrix-linked resource contention or energy.
