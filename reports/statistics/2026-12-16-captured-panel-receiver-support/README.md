# Panelwise receiver support on captured operands

This replay uses the same 96 low-bit ConvNeXtV2 projection cases, fixed weights
and imposed clamped L2 normalization as the earlier captured frontier. It
reconstructs the separate K128 and K256 partial products and conditions the
receiver error set on those vectors. Each panel also supplies three source
moments and a prepared scalar spectral bound or an input-Gram diagonal
majorant. The exact support function uses independent panel operator
constraints. This class contains the actual weights as well as compatible
alternative weight banks.

Both sufficient tests, the separate axial/transverse test and the joint
support bound, admit zero cases at every tested tolerance. At the loosest
minimum cosine of 4/5, the actual reference accepts all 96 cases:

| Panels | Prepared metric | Clamp proved | Certified | Compatible adverse output verified |
| --- | --- | ---: | ---: | ---: |
| K128 | Scalar | 11 | 0 | 11 |
| K128 | Input diagonal | 22 | 0 | 22 |
| K256 | Scalar | 11 | 0 | 11 |
| K256 | Input diagonal | 16 | 0 | 16 |

An adverse output uses the same panel observations and meets their declared
operator bounds, but violates the receiver tolerance. In those cases the
observations alone cannot guarantee the contract for the compatible class.
The search looked for these witnesses after establishing the clamp condition;
it draws no such conclusion for the remaining cases. The report retains
each witness and its independent rational verification. A separate two-panel
control retains the analytical separation between merged and partial
observations.

For K384 and an N128 FP32 output port, exposing three K128 vectors costs
1536 logical bytes per output row, or 1024 additional bytes over a single
merged vector. The two K256 vectors cost 1024 bytes, or 512 additional bytes.
If the array already exports these partials, the question becomes their
lifetime and the service cost of the observer. If it coalesces them
internally, these counts identify the new output obligation. They are
not chip transactions, timing, or energy measurements.

The [verification record](index.json) binds all 96 input cases, both panel
layouts, the four rejected controls and retained witnesses to the
[hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49681602230).
