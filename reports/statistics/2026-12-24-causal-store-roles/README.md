# Which memory decisions can wait for an observation?

In the [known service calendar](../2026-12-24-temporal-store-roles/README.md)
the allocator knows the last use of every slot. In the
[sequential packet case](../2026-12-24-grn-overlap-packets/README.md)
the byte count is ready before the switch. Here every branch is revealed
just before its own service window. The same physical placement must
work for all possible next observations. Capacity, record contents and
allowed service stay fixed across the methods.

## Tree of observations

Initially there are a switchable argument slots and C−a permanent result
slots. A switch is one-way. An exchange register is charged outside C.
At a node there are x private inputs, z private sums and n intermediate
units. The private demands can be assigned afresh at a boundary. Any
specified number of intermediates may retire by choice, and new ones
can be deposited in either store. Survivors that stay on one side keep
their physical addresses. Changing side requires a transfer. There is no
dependence on numerical contents or hidden record identities. A service
window admits u moves to arguments, v to results and g switches. A shared
switch consumes one of the u credits.

The [compiler](../../../scripts/causal_store_roles.py) predicts two bounds
each on switched slots, intermediates in argument storage and their sum.
The [independent oracle](../../../scripts/check_causal_store_roles.py)
represents physical slots by address sets. It tries retiring subsets,
permutations of survivor destinations and all configurations reachable
at the next observation. It tests every admissible entry placement and
checks the particular next state selected for each feasible branch.
The root is allowed to choose one initial placement.

| Bounded check | Count |
|---|---:|
| Binary observation trees, depth 3, 1–4 slots | 1120 |
| Trees with a feasible root | 679 |
| Nodes including leaves | 16800 |
| Physical entry placements | 100949 |
| Selected next states with physical continuations | 51202 |

All comparisons agreed. Trees use seed 24012026, 80 per (C,a).
These are generated inputs to a formal resource model. They are not a
sample of how often real graph branches occur. The random suite tests
neither future-dependent address restrictions nor a dedicated argument
bank mixed with switchable argument banks.

## Early signal and whole sectors

Keep k records, k argument slots and k+b result slots. The late signal
requests k−d private inputs and d private sums for any integer d from
0 to k. The early placement is common to every d that receives the same
message. Each early message can choose its own initial configuration.

For unit switches the predicted minimum message count is

    ceil((k+1)/(1+b+v+u+g))     independent
    ceil((k+1)/(1+b+v+u))       shared

For whole sectors of B slots, let W=b+v+u and t be zero for independent
or one for shared service. With no message, j switches can cover the
integer range from jB to W+j(B−t) using the common placement of min(k,v)
records in the argument store. To cover the whole domain the intervals
must reach k without an earlier gap. The oracle enumerates initial
placements by counts, builds the attainable final demands, and tests
set coverage. For unit switches it minimizes the message count by subset
dynamic programming. For whole sectors it checks only full coverage by
a single common placement. This event check uses exchangeable counts,
separate from the physical tree enumerator above.

| Check | Cases |
|---|---:|
| All k=1…7, B dividing k, b,u,v,g=0…k and both services | 45906 |
| Cases requiring an early signal | 4724 |
| Both extremes possible from one state but no state covers every demand | 1222 |
| Unit-sector minimum alphabet comparisons | 17542 |

All predictions matched. With k=8, B=4 and two independent switches
but no movement or extra capacity, the reachable counts from a
placement supporting d=0 are 0, 4 and 8. This larger illustration
follows analytically and is outside the enumerated suite.

## Reproduce

Use the [recorded revision](https://github.com/Vokerlee/tensor-inference-experiments/commit/8caf8ce5527fe986bb2403d73e376f37eac763d8)
and [CPU workflow](../../../.github/workflows/causal-store-roles.yml).
The scripts use only Python standard library modules.

    python3 -B scripts/check_causal_store_roles.py --output result.json

[Counts](result.json) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51486304097)

Early messages are an information requirement, not evidence that the
producer knows them in time. No silicon timing, network quality or
distribution over late splits follows from these counts.
