# Input format and the next write to a result buffer

## Predictions fixed before execution

Cross the two matrix issue geometries with the two storage layouts from
[the prior static controls](../2026-12-19-last-read-static-controls/README.md).
Keep the FP32 return width and vector service unchanged. Use four rows of
four planes, eight tiles, and a reduction of 768 values per plane. A
K128 path issues six fragments per tile and K256 issues three. One
matrix issue per tick and no feeder gaps isolate issue geometry.
Separate named working and handoff slots should avoid overwrite stalls
in both formats. Alias the working and handoff addresses and expect the
dense K256 calendar to stall two ticks. The K128 calendar should stay
unchanged. Check that the aliasing delay disappears if the next plane
waits two ticks after the third row's closing sweep.

For the orthogonal numeric test, use two identical output columns and
the frozen source family in the E4M3 reference simulator. All-one
weights and 768 copies of 129/128 give a common output shift after
rounding to E4M3. A contrast should cancel it and a thresholded ReLU
should expose it. The prescribed absolute output tolerance is 1/4 for
both receiving graphs. With prepared operands and sufficient storage,
the narrow schedule should be preferable for the contrast and
inadmissible for the ReLU. These are constructed arithmetic and timing
controls. Three equal 256-value blocks form the numeric projection. The products
and every intermediate sum are exactly representable in FP32, so the
order of their merge is immaterial for this test. The tests isolate an
error mechanism and a service mechanism, then combine the restrictions
in a finite choice table. They supply no measured end-to-end speedup.
