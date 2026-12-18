"""Compare certified carriers on both sides of a native SANA vector join."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from audit_sana_gated_carrier import CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, encoded_error, native_rows
from gated_skip_sidecar import outward
from residual_placement_feedback import controls as feedback_checks, feedback
from residual_placement_service import RAW, controls as service_checks, service
from shared_skip_rounding import norm_constrained_charge, norm_floor, rounded


BITS = 8
MINIMUM = 2*GRID_BITS+EXTRA-133
DIVISORS = (128,256,512)
SITES = {'receiver':'r'*9, 'producer':'p'*9, 'prefix':'ppprrrrrr',
         'interleave':'rprprprpr', 'both':'b'*9}
BASELINES = ('raw_home','raw_pre','raw_product','raw_post')
POLICIES = (*BASELINES,'pre','product','post','home')
FEEDBACK_PROFILES = tuple(product((128,256,512),(0,3,9),(64,128),(32,64),(3,6)))
STRATEGIES = ('none','raw_ack','seed1','seed3','all_ack')


def finite(value):
    return rounded(value,BITS,MINIMUM)


def decoded(values, book):
    fractional,errors,_ = encoded_error(values,book)
    return [rounded((r<<fractional)+e,BITS,MINIMUM+fractional)>>fractional
            for r,e in zip(values,errors,strict=True)]


def panel(value, gate, skip):
    wide_inputs = tuple((g*x)<<EXTRA for g,x in zip(gate,value,strict=True))
    wide_product = tuple(map(finite,wide_inputs))
    skip_values = tuple(x << (GRID_BITS+EXTRA) for x in skip)
    ref = tuple(finite(s+a) for s,a in zip(skip_values,wide_product,strict=True))
    signal = sum(x*x for x in ref)
    energy = outward(sum(s*s for s in skip_values))
    peak = max(map(abs,skip_values))
    lower = norm_floor(energy,wide_product,BITS,MINIMUM)
    assert lower<=signal
    pre,middle,post = [[('bf16',RAW,0,0)] for _ in range(3)]
    received = {'bf16':signal}
    for name,payload,book in CODEBOOKS:
        common,delta,_ = encoded_error(value,book)
        low_product = tuple(finite(u+((g*d)<<(EXTRA-common)))
                            for u,g,d in zip(wide_inputs,gate,delta,strict=True))
        recovered = [finite(s+b) for s,b in zip(skip_values,low_product,strict=True)]
        before = sum((v-r)**2 for v,r in zip(recovered,ref,strict=True))
        received[name] = sum(v*v for v in recovered)
        support = norm_constrained_charge(tuple(zip(wide_product,low_product,strict=True)),energy[1],peak,
                                          BITS,MINIMUM)
        assert before<=support
        pre.append((name,payload,before,support))
        rounded_product = decoded(wide_product,book)
        gated_error = sum((finite(s+b)-r)**2 for s,b,r in zip(skip_values,rounded_product,ref,strict=True))
        gated_bound = norm_constrained_charge(tuple(zip(wide_product,rounded_product,strict=True)),energy[1],peak,
                                              BITS,MINIMUM)
        assert gated_error<=gated_bound
        middle.append((name,payload,gated_error,gated_bound))
        narrowed = decoded(ref,book)
        after = sum((a-b)**2 for a,b in zip(narrowed,ref,strict=True))
        post.append((name,payload,after,after))
    return dict(signal=signal,lower=lower,pre=pre,product=middle,post=post,received=received)


def menu(tile, site, route, divisor):
    remote_pre = site=='r' and route!='post'
    credit = tile['lower' if remote_pre else 'signal']
    moving_skip = site=='p' and route!='post' or site=='r' and route=='post'
    surcharge = 6 if remote_pre else RAW if moving_skip else 0
    return [(route,name,size,credit-divisor**2*(bound if remote_pre else actual),surcharge,actual)
            for name,size,actual,bound in tile[route]]


def locality(site):
    return 'pre' if site=='r' else 'post'


def chooses(tiles, sites, policy, divisor):
    wallet,spent,signal = 0,0,0
    selection = []
    for tile,site in zip(tiles,sites,strict=True):
        route = locality(site) if policy in ('raw_home','home') else policy.removeprefix('raw_')
        proposed = menu(tile,site,route,divisor)
        if policy in BASELINES:
            path,name,size,_,surcharge,error = proposed[0]
            surcharge = 0 if site=='r' and route!='post' else surcharge
            move = 0
        else:
            path,name,size,move,surcharge,error = min((x for x in proposed if wallet+x[3]>=0),
                                                     key=lambda x:(x[2],-x[3],x[1]))
        wallet += move
        signal += tile['signal']
        spent += divisor**2*error
        assert wallet>=0 and spent<=signal
        selection.append((path,name,size,surcharge))
    return selection


def best_bytes(menus):
    """Dominance-pruned exact optimization over frozen prefixes."""
    frontier = {0:0}
    for options in menus:
        batch = {}
        for total,credit in frontier.items():
            for payload,move in options:
                funds = credit+move
                if funds>=0:
                    byte_count = total+payload
                    batch[byte_count] = max(funds,batch.get(byte_count,-1))
        frontier = {}
        maximum = -1
        for size,credit in sorted(batch.items()):
            if credit>maximum:
                frontier[size] = credit
                maximum = credit
    return min(frontier)


def joint(tiles, sites, divisor):
    choices = []
    for tile,site in zip(tiles,sites,strict=True):
        both = [option for route in ('pre','product','post') for option in menu(tile,site,route,divisor)]
        choices.append([(o[2]+o[4],o[3]) for o in both])
    return best_bytes(choices)


def controls():
    checked = service_checks()+feedback_checks()
    catalogs = [[(1,-2),(3,1)],[(2,-3),(4,2)],[(1,0),(2,2)]]
    for menus in product(catalogs,repeat=4):
        valid = []
        for combination in product(*menus):
            credit = 0
            for _,move in combination:
                credit += move
                if credit<0:
                    break
            else:
                valid.append(sum(size for size,_ in combination))
        assert valid and min(valid)==best_bytes(menus)
        checked += 1
    return checked


def profile(sites, selection, lag, lanes, wire, price, dynamic):
    routes = [(route,dynamic) for route,_,_,_ in selection]
    choices = [size for _,_,size,_ in selection]
    result = service(sites,routes,choices,lag,lanes,wire,price)
    assert result['forward']+result['reverse']==sum(size+extra for _,_,size,extra in selection)
    return result


def summarize(rows, cohorts):
    tables = []
    for site,lag,(lanes,wire,price),divisor in product(SITES,(0,3,9),
                                                    ((64,32,'light'),(64,32,'middle'),
                                                     (128,64,'light'),(32,16,'middle')),
                                                    (128,256)):
        all_row = []
        for row in rows:
            paths = row['placements'][site][divisor]
            all_row.append({name:profile(SITES[site],path,lag,lanes,wire,price,name not in BASELINES)
                            for name,path in paths.items()})
        score = {}
        for mode in POLICIES:
            fields = ('last','first','forward','reverse','sender_ticks','receiver_ticks')
            score[mode] = dict(mean={k:sum(r[mode][k] for r in all_row)/len(rows) for k in fields},
                               peak={k:max(r[mode][k] for r in all_row) for k in
                                     ('carrier_peak','sink_carrier_peak','skip_p_peak','skip_r_peak')},
                               faster=sum(r[mode]['last']<min(r[k]['last'] for k in BASELINES) for r in all_row))
        ties = Counter()
        for row in all_row:
            low = min(r['last'] for r in row.values())
            ties[tuple(k for k in POLICIES if row[k]['last']==low)] += 1
        tables.append(dict(site=site,lag=lag,lanes=lanes,wire=wire,price=price,divisor=divisor,
                           paths=score,ties=[(k,v) for k,v in sorted(ties.items())]))
    # Concatenate the fixed row order within each capture call. Numeric budgets
    # remain per-row; this prices service backlog over a sustained stream.
    streaming = []
    for site,lag,(lanes,wire,price) in product(SITES,(0,3),
                                             ((64,32,'light'),(64,32,'middle'),(128,64,'light'))):
        factor = len(cohorts[0])
        score = {mode:[] for mode in POLICIES}
        for cohort in cohorts:
            paths = [item['placements'][site][256] for item in cohort]
            for mode in POLICIES:
                selected = [item for p in paths for item in p[mode]]
                score[mode].append(profile(SITES[site]*factor,selected,lag,lanes,wire,price,mode not in BASELINES))
        streaming.append(dict(site=site,lag=lag,lanes=lanes,wire=wire,price=price,
                              paths={mode:dict(last=sum(x['last'] for x in trace)/len(cohorts),
                                               buffer=max(x['carrier_peak'] for x in trace))
                                     for mode,trace in score.items()}))
    return tables,streaming


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    checks = controls()
    rows = []
    summaries = {(p,s):Counter() for p in FEEDBACK_PROFILES for s in STRATEGIES}
    for (call,row),gate,value,skip in native_rows():
        tiles = [panel(value[i:i+PANEL],gate[i:i+PANEL],skip[i:i+PANEL]) for i in range(0,CHANNELS,PANEL)]
        placements,joints = {},{}
        for site,owners in SITES.items():
            placements[site] = {d:{p:chooses(tiles,owners,p,d) for p in POLICIES} for d in DIVISORS}
            if row==0:
                joints[site] = {d:joint(tiles,owners,d) for d in DIVISORS}
        for profile in FEEDBACK_PROFILES:
            baseline = feedback(tiles,*profile,'none')
            for name in STRATEGIES:
                record = baseline if name=='none' else feedback(tiles,*profile,name)
                total = summaries[profile,name]
                total.update(record)
                total['peak_max'] = max(total['peak_max'],record['peak'])
                total['byte_savings'] += int(record['body']+record['ack_bytes']<baseline['body'])
                total['early'] += int(record['last']<baseline['last'])
        rows.append(dict(call=call,row=row,placements=placements,oracle=joints))
    assert len(rows)==896
    cohorts = [rows[start:start+16] for start in range(0,len(rows),16)]
    tables,streaming = summarize(rows,cohorts)
    arg.output.parent.mkdir(parents=True,exist_ok=True)
    totals = [dict(profile=p,strategy=s,tallies=values) for (p,s),values in summaries.items()]
    arg.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks,records=rows,profiles=tables,
                                                        streaming=streaming,feedback=totals),
                                                   allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
