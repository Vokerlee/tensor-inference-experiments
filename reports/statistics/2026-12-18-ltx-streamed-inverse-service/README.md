# Streaming a Winograd inverse under finite result and receiver service

The [banked LTX replay](../2026-12-17-ltx-banked-lowering-schedule)
reserves sixteen completed Winograd plane vectors and four spatial
destinations per tile and output panel. This experiment permits a
separable local inverse to consume each completed plane as it arrives.
The new schedule reserves nine N128 FP32 vectors per tile and panel:
four spatial accumulators, two first-stage temporaries, a two-vector
handoff and one current or partially reduced array result. Each
record stays reserved through its final spatial return. The barrier
control reserves twenty vectors and runs the same inverse service after
the last plane. It reuses already consumed plane slots for intermediates.
Direct im2col uses the original four-vector result record.

The same archived K256/N128 INT8 issue geometry, banked preparation
calendar, 2 MiB operand store, prepared-weight LRU and batch-size
menu apply. This replay uses aligned split bank ports and retains
the original preparation order. Raster and column traversal change
the array's inverse dependency order and can change when prepared
operands can issue. Within each plane the increasing K-fragment order
is preserved. A full N128 FP32 return is 512 B. All local inverse
variants and im2col return four spatial vectors per tile and panel.

The first inverse stage accepts one plane per tick using two add
slots and a copy path. The second stage has one add slot and one
copy slot per tick. The handoff can be written at the end of its old
pair's last read tick. The two stages perform 24 vector adds and
12 assignments per tile and panel. The top spatial pair can return
when the third row of the dimension-major program has completed its
second-stage update. The other pair waits for the fourth. A finite
current-plane latch stalls subsequent array issue if its finished
value cannot be handed off. The sweep also runs with the second
stage shared by channel RMSNorm. An eligible normalization gets
priority at a row-service boundary and holds the shared unit for
its modeled nonpreemptive duration. Its input staging is a separate
receiver reservation outside the swept result-record pool, common to
both convolution algorithms. For call 1, staging the whole region
requires 32 spatial sites × 8 panels × 512 B = 128 KiB under the
parent replay's full-region staging convention.

The [inverse-state archive](../2026-12-17-ltx-inverse-state-schedule)
supplies the matching horizontal-first and vertical-first FP32
error records. Both include the convolution bias and are compared
against the same binary64 spatial reference as direct im2col.
The receiver comparison also uses the archived errors after non-affine
RMSNorm at the declared LTX cut. Quality decisions use these archived
errors retrospectively. The service model prices the arrival and
parentheses of the corresponding arithmetic graph, with no new
model execution. At the RMSNorm cut, both inverse arithmetic orders
have the same eligibility counts at 1/128. Their best streamed
completion times differ in 355 of 1,600 scenario rows.

## Result memory can change weight reuse before it changes the arithmetic

With eight tiles, a 4,608 B streamed record admits an eight-tile
batch at 36 KiB. A 10,240 B barrier record needs 80 KiB to admit
that batch. If a scan visits more distinct blocks than the cache
holds, an identical cyclic LRU scan reloads every block. The LTX
call 1 panel contains 192 Winograd blocks and the cache has room for
51 after reserving the LHS operands. Moving from batches of two
tiles to eight reduces Winograd loads in that profile by a factor
of four. The unchanged packed im2col can already batch eight
tiles in 16 KiB.

Call 1 has 1,024 input and output channels. Both routes meet the
1/128 relative RMS limit after RMSNorm on its captured comparison
region. The table uses preparation pitch one, one tick per matrix
issue, four ticks per returned vector and a dedicated RMSNorm unit.
It gives completion after RMSNorm and the number of prepared RHS
loads for the fastest schedule examined for each route.

| Result budget | Implicit im2col ticks / loads | Winograd barrier ticks / loads | Winograd stream ticks / loads |
| ---: | ---: | ---: | ---: |
| 16 KiB | 40,812 / 864 | 125,720 / 12,288 | 68,978 / 6,144 |
| 32 KiB | 40,112 / 864 | 69,650 / 6,144 | 41,720 / 3,072 |
| 36 KiB | 40,112 / 864 | 69,650 / 6,144 | 29,356 / 1,536 |
| 64 KiB | 40,112 / 864 | 42,296 / 3,072 | 29,020 / 1,536 |
| 2 MiB | 40,112 / 864 | 28,957 / 1,536 | 28,936 / 1,536 |

The sharp change at 36 KiB follows the available weight-sharing
batch. With room for the same batch and the same RHS traffic at
2 MiB, the advantage over the barrier is 21 modeled ticks.
Compared with im2col, the 36 KiB stream still performs more RHS
loads. The same completion calculation does not determine the
energy ordering.

## Earlier inverse work can contend with the receiver

Call 23 has 256 input and 256 output channels. At 36 KiB, with
the same preparation, issue and link speeds as above and shared
RMSNorm, the barrier completes after 1,897 ticks and the stream
after 1,962. Both visit 96 RHS blocks in panel order. The
stream accrues 112 ticks of matrix-result handoff stalls, while
the barrier decouples production with stored planes. This is a
case where the streamed state fits and still loses under a
downstream service dependency. Im2col completes after 2,409 ticks
in the same modeled comparison.

At 36 KiB and a 1/128 relative RMS budget, the model chooses
streamed Winograd in 85 of 105 RMSNorm regions with dedicated
service and im2col in 17. Three have no admissible candidate in
the tested INT8 menu. With shared service it chooses streamed
Winograd in 25, barrier Winograd in 38 and im2col in 39, with
the same three without a candidate. These counts repeat model
shapes and are not independent device measurements. A real-time
selector would need a causal quality guard and a legal fallback.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50165726915)
evaluates 45 archive calls, 232 spatial regions and 105 RMSNorm
regions. Across capacity, issue, return, preparation and
receiver scenarios it verifies 5,200 profiles. Controls
check 16 inverse basis directions, 625 FP32 cases of the two
axis orders and 128 continuously arriving planes. The two
successful runs agree on the controls and every profile.
The [manifest](index.json) preserves 14 source and input objects
and all four hosted logs. The first attempt caught a handoff
boundary error, and the second exceeded the memory bound with
oversized cached request lists. The final CPU replay took
68 seconds with 338,136 KiB peak RSS. The board-specific source
bank mapping, native hardware time, energy and model task
quality are outside this replay.
