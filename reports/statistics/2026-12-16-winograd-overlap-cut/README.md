# Shared input overlap and Winograd reconstruction state

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49687517617) evaluates a stream of contiguous F(2,3) tiles of valid unit-stride convolution. For an `h × w` tile cohort the shared input has shape `(2h+2) × (2w+2)`. The cut is before the final central transform plane, with outputs required downstream across the cut and no replay. Given the suffix observation map `F` and the required convolution output map `Y`, the exact linear state dimension is `rank([F; Y]) - rank(F)`. This is a dimension of retained information. A particular implementation pays for acquiring, updating and decoding it.

| Tile cohort | Dimension with one separable filter | Dimension with two opposing corner filters | Full output dimension |
|---|---:|---:|---:|
| 1 × 1 | 4 | 4 | 4 |
| 1 × 3 | 12 | 12 | 12 |
| 2 × 4 | 32 | 32 | 32 |
| 3 × 3 | 35 | 36 | 36 |
| 3 × 5 | 57 | 60 | 60 |
| 5 × 6 | 108 | 120 | 120 |

The 48 rank cases cover six cohort sizes, all four central last planes and two filter banks. For the separable outer product of `(1, 3, 7)`, the dimension is `4hw - max(h-2,0)max(w-2,0)`. With two input channels and one nonzero filter corner in each, the dimension is `4hw`. The producer constructs integer stencil matrices and uses exact elimination. An independent auditor constructs dense input-coefficient maps and checks their ranks modulo 101 against the predicted cases.

The two-channel finite family supplies `D` and `-D` to opposite corner filters. On the common last plane `(1, 1)` the output is always zero. The convolution output is `D[i,j] - D[i+2,j+2]`, with `D` zero outside the output rectangle. Descending substitution recovers `D`. Thus an `L`-value alphabet needs `4hw log₂ L` bits of state per independently coupled output channel. The lower bound also holds when each integer output must have absolute error below one half. It applies to the declared boundary even when the state encoder is nonlinear.

The native cases comprise 66 INT4, 66 E2M1, 138 E4M3FN and 2778 BF16 records. The test exhausts the binary one-tile domain and checks basis and patterned cases for the larger alphabets and rectangles. INT4 and E2M1 weights use scale 1/4. The operand legality, FP32-exact accumulation and resulting examples use this fixed representation. Deployed scale policies, physical energy, latency and neural task accuracy remain outside the experiment. Four corrupted controls were rejected. The complete rank records, native witnesses and audit are in the [indexed archive](index.json).
