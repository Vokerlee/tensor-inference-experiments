# Paired FP32 retirement arithmetic control

Clean public sourcecf3090bb checks1,566,696 uniform integer-dot cases and147,456
rounding/cancellation boundary values. All outputs match once-rounded exact
integer results bitwise after canonicalizing integer zero.

Every wide source integer from-32639 through32639 is tested with six repeated
signed INT8 weights and K=1,7,128,256. Directed partial dots also exercise large
FP32 exponents, halfway cases and cancellation. These are synthetic arithmetic
cases, not captured neural inference or a target clock/energy measurement.

One compressed JSON retains all case fingerprints and counters. Successful
bounded execution state/log are byte-exact hardlinks. The streaming receiver
requires512B additional partial storage at N128, separate from the caller-owned
512B matrix output vector. Source scratch, mask/exponent queues and six-plane
inverse results remain additional. IEEE nearest-even part arithmetic and strict
row order are explicit assumptions; non-IEEE backends require their own checks.
