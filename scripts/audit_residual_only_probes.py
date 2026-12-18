"""Compare a residual-only probe with reusing it for an output correction."""

import argparse
from fractions import Fraction
import gzip
import json
from pathlib import Path
from audit_causal_affine_exclusion import FINE, TILE, ceil_div, ceil_root, dot, dyadic_step, energy, encode_source, nearest, rn32
from audit_paid_residual_route import RowRun, delta, enough, passes, prepare_weights
from learned_column_observer_inputs import PROTOCOL, captured
from whole_receiver_bounds import gram, limits
from whole_receiver_proposals import jacobi


RANKS = (4, 8, 16, 32, 64, 96, 128)
FRAME_SCALE = 1 << 14


def pair(values):
    return [b-a for a,b in zip(values[::2],values[1::2],strict=True)]


def receiver_weights(weights):
    return [delta(b,a) for a,b in zip(weights[::2],weights[1::2],strict=True)]


class ResidualFrame:
    def __init__(self, weights):
        self.dimensions = tuple(rank for rank in RANKS if rank <= len(weights))
        columns = list(zip(*weights,strict=True))
        geometry = gram(columns)
        candidates, _ = jacobi(geometry)
        directions = sorted(zip(*candidates,strict=True),
                            key=lambda v: sum(dot(v,g)*a for g,a in zip(geometry,v,strict=True)), reverse=True)
        self.basis = [[round(a*FRAME_SCALE) for a in v] for v in directions[:self.dimensions[-1]]]
        self.exact = [[dot(v,c) for c in columns] for v in self.basis]
        self.narrow, self.errors = [], []
        for row in self.exact:
            step = dyadic_step(max(map(abs,row)),32767)
            packed = [nearest(x,step)*step for x in row]
            self.narrow.append(packed)
            self.errors.append(energy(delta(row,packed)))
        self.ranks = {}
        self.spectral_lower = {}
        for rank in self.dimensions:
            vectors = self.basis[:rank]
            cmin,cmax = limits(gram(list(zip(*vectors,strict=True))))
            assert cmin > 0
            probe_columns = list(zip(*self.exact[:rank],strict=True))
            tail = [[FRAME_SCALE**2*x-dot(v,d) for x,d in zip(w,probe_columns,strict=True)]
                    for w,v in zip(weights,zip(*vectors,strict=True),strict=True)]
            spectral = limits(gram(list(zip(*tail,strict=True))))[1]
            self.ranks[rank] = cmin,cmax,spectral
            for additional in (1,2):
                count = rank+additional
                if count <= len(weights):
                    rows = self.basis[:count]
                    packed = self.exact[:count]
                    upper = limits(gram(list(zip(*rows,strict=True))))[1]
                    lower = limits(gram(list(zip(*packed,strict=True))))[0]
                    self.spectral_lower[rank,additional] = Fraction(max(0,lower),upper)

    def observe(self, operand, ideal, rank):
        input_energy = energy(operand)
        measured = [dot(q,operand) for q in self.narrow[:rank]]
        noise = ceil_root(sum(ceil_root(e*input_energy)**2 for e in self.errors[:rank]))
        exact = [dot(v,ideal) for v in self.basis[:rank]]
        assert energy(delta(measured,exact)) <= noise**2
        cmin,cmax,spectral = self.ranks[rank]
        tail = ceil_root(ceil_div(spectral*input_energy,FRAME_SCALE**4))
        head = ceil_div((ceil_root(energy(measured))+noise)**2,cmin)
        radius = ceil_root(head+tail**2)
        columns = list(zip(*self.basis[:rank],strict=True))
        estimate = [nearest(dot(v,measured),FRAME_SCALE**2) for v in columns]
        approximation = ceil_div(ceil_root(cmax)*noise,FRAME_SCALE**2)+ceil_root(len(ideal))
        exact_tail = ceil_root(ceil_div(energy(a*FRAME_SCALE**2-dot(v,exact)
                                              for a,v in zip(ideal,columns,strict=True)),FRAME_SCALE**4))
        assert exact_tail <= tail
        assert energy(ideal) <= radius**2
        assert energy(delta(ideal,estimate)) <= (tail+approximation)**2
        return radius, estimate, tail+approximation, exact_tail+approximation


def relative_enough(squared_length, radius, divisor):
    return (divisor+1)**2 * radius**2 <= squared_length


def linear_passes(reference, received, divisor):
    return divisor**2*energy(delta(reference,received)) <= energy(reference)


def control():
    tests = 0
    for y in range(1,32):
        for eps in range(4):
            for d in (2,4,8):
                if relative_enough(y*y,eps,d):
                    assert all(linear_passes((x,),(y,),d) for x in range(y-eps,y+eps+1))
                    tests += 1
    return tests


def inspect(replay, weights, operand, rms_frame, contrast_frame, epsilon):
    low = [v for i in range(0,len(operand),TILE) for v in encode_source(operand[i:i+TILE],"E4M3")]
    residual = delta(operand,low)
    ideal = [dot(w,residual) for w in weights]
    received = replay.outputs[0]
    reference = replay.ref
    port = 2*replay.radial_port
    assert energy(delta(delta(reference,received),ideal)) <= port**2
    rms_baseline = {str(d):replay.evaluate(epsilon,d)["stats_only"]["issues"] for d in (64,128)}
    paired_base = pair(received)
    paired_ref = pair(reference)
    modes = {}
    for name,y,x,e,frame,radius in (("rms",received,reference,ideal,rms_frame,port),
                                    ("contrast",paired_base,paired_ref,pair(ideal),contrast_frame,ceil_root(2*port**2))):
        variants = {}
        actual_base = {d:(passes(x,y,epsilon,d) if name=="rms" else linear_passes(x,y,d)) for d in (64,128)}
        for rank in frame.dimensions:
            observed, correction, corrected_radius, oracle_tail = frame.observe(residual,e,rank)
            candidate = [rn32(a+b,replay.exp) for a,b in zip(y,correction,strict=True)]
            rounding = ceil_root(energy(c-a-b for c,a,b in zip(candidate,y,correction,strict=True)))
            observed += radius
            corrected_radius += radius+rounding
            oracle_tail += radius+rounding
            assert energy(delta(x,y)) <= observed**2
            assert energy(delta(x,candidate)) <= corrected_radius**2
            assert energy(delta(x,candidate)) <= oracle_tail**2
            cases = {}
            sigma_lower = frame.spectral_lower.get((rank,2 if name == "rms" else 1),0)
            unseen_power = sigma_lower * energy(residual)
            for d in (64,128):
                if name=="rms":
                    accept = enough(energy(y),observed,epsilon,d)
                    repaired = enough(energy(candidate),corrected_radius,epsilon,d)
                    oracle = enough(energy(candidate),oracle_tail,epsilon,d)
                    realized = passes(x,candidate,epsilon,d)
                else:
                    accept = relative_enough(energy(y),observed,d)
                    repaired = relative_enough(energy(candidate),corrected_radius,d)
                    oracle = relative_enough(energy(candidate),oracle_tail,d)
                    realized = linear_passes(x,candidate,d)
                assert (not accept or actual_base[d]) and (not repaired or realized) and (not oracle or realized)
                cases[str(d)] = dict(observe=accept, repair=repaired, repair_actual=realized, oracle_tail=oracle,
                                     ball_obstruction=(d*d-1)*unseen_power>energy(y))
            variants[str(rank)] = dict(cases=cases,
                                      radius_ratio_squared=observed**2/max(energy(delta(x,y)),1),
                                      corrected_ratio_squared=corrected_radius**2/max(energy(delta(x,candidate)),1))
        modes[name] = dict(actual=actual_base, ranks=variants)
    return dict(modes=modes, baseline=rms_baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    raw, rows, bias, epsilon, source = captured(spec,return_source_exponent=True)
    blocks,spectral,extents,templates = prepare_weights(raw)
    weights = [list(v for tile in pieces for v in tile) for pieces in zip(*blocks,strict=True)]
    frames = (ResidualFrame(weights), ResidualFrame(receiver_weights(weights)))
    exponent = source["common_exponent"]-40
    bias = [b*FINE**2 for b in bias]
    epsilon *= FINE**4
    checks = control()
    records = []
    for position,row in zip(source["selected"],rows,strict=True):
        operand = [x*FINE for x in row]
        replay = RowRun(blocks,spectral,extents,templates,bias,operand,"E4M3",exponent)
        records.append(dict(row=position,**inspect(replay,weights,operand,*frames,epsilon)))
    assert len(records) == 48
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,source=source,records=records),
                                                      allow_nan=False).encode(),mtime=0))


if __name__ == "__main__":
    main()
