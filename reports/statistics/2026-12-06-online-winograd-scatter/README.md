# Six-plane FP32 Winograd output retirement

The [complete report](online-winograd-scatter-20261206/report.json.gz) checks all
48 frozen horizontal-first raw post8 operator cases. All 4521984 final output
words match the previous column-scatter baseline; scalar addition counts match.
276480 output vectors are retired through N<=128 collectors.

Each collector retains two vertical and four spatial FP32 planes, plus the
caller-owned retired vector. Maximum sampled retained state is 196608 bytes;
maximum retired vector is 512 bytes. All panels coexist only in the offline
oracle. A deployed N-outer plan uses one panel with full weight-context ordering.

Source 8bbc2739 was clean/public; the successful bounded process state/log are
hardlinked. Matrix products/scaling use the established executor and no extra
product is introduced by the read-only tap. This validates collector arithmetic
and state, not independent neural quality, physical RMW throughput or energy.
