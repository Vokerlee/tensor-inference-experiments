"""Keep count-selected witnesses and complete signed comparison vectors."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


def general_bytes(row):
    return sum(value for name, value in row['actions'].items() if name.startswith('gm_') and name.endswith('_bytes'))


def main():
    root = Path.cwd()
    path = root/'results/panel-representations-v3-20261208/report.json'
    audit_path = root/'results/panel-representations-audit-v3-20261208/report.json'
    source, audit = json.loads(path.read_text()), json.loads(audit_path.read_text())
    assert source['status']==audit['status']=='complete'
    assert audit['source']['sha256']==digest(path)
    choices = defaultdict(list)
    for pi,profile in enumerate(source['profiles']):
        shape = tuple(profile['shape'][name] for name in ('height','width','channels','outputs'))
        representation = profile['representation']
        if representation=='raw':
            family = 'raw-original' if profile['layout']=='stream' or (profile['layout']=='column' and profile['panel_block']==1) else 'raw-paid-reuse'
        elif representation=='producer':
            family = f"producer-{profile['parts']}-"+('original' if profile['layout']=='stream' else 'paid-reuse')
        else:
            family='materialized'
        for ri,row in enumerate(profile['frontier']):
            choices[shape,family].append((pi,ri,row))
    selected=[]
    ids={}
    for (shape,family),rows in choices.items():
        for objective in ('program-first','general-first'):
            def cost(record):
                row=record[2]
                program=row['actions']['array_program_code_bytes']
                general=general_bytes(row)
                return ((program,general) if objective=='program-first' else (general,program))+(row['actions']['operand_code_buffer_write_bytes'],row['extra_actions']['operand_code_buffer_read_bytes'])
            pi,ri,row=min(rows,key=cost)
            profile=source['profiles'][pi]
            selected.append(dict(shape=list(shape),family=family,objective=objective,profile=pi,row=ri,
                                 candidates=len(rows),fill=profile.get('fill'),layout=profile.get('layout','materialized'),block=profile['panel_block'],
                                 policy=profile['policy'],tile_windows=row['tile_windows'],cohorts=row['cohorts'],
                                 program_code_bytes=row['actions']['array_program_code_bytes'],
                                 listed_general_bytes=general_bytes(row),actions=row['actions'],extra_actions=row['extra_actions']))
            ids[shape,family,objective]=(pi,ri,row)
    comparisons=[]
    for shape in sorted({key[0] for key in ids}):
        for objective in ('program-first','general-first'):
            raw_old=ids[shape,'raw-original',objective]
            raw_new=ids[shape,'raw-paid-reuse',objective]
            # Compare matched selector objectives without assigning widths or
            # transfer edges a fabricated common energy price.
            for name in ('raw-paid-reuse','producer-1-original','producer-1-paid-reuse',
                         'producer-2-original','producer-2-paid-reuse','materialized'):
                selected_id=ids[shape,name,objective]
                reference = raw_old if name=='raw-paid-reuse' else min((raw_old,raw_new),key=lambda record:(record[2]['actions']['array_program_code_bytes'],general_bytes(record[2])) if objective=='program-first' else (general_bytes(record[2]),record[2]['actions']['array_program_code_bytes']))
                base=reference[2]['actions']|reference[2]['extra_actions']
                current=selected_id[2]['actions']|selected_id[2]['extra_actions']
                comparisons.append(dict(shape=list(shape),objective=objective,candidate_family=name,
                                        reference=dict(profile=reference[0],row=reference[1]),
                                        candidate=dict(profile=selected_id[0],row=selected_id[1]),
                                        signed_actions_reference_minus_candidate={key:base[key]-current[key] for key in base}))
    output=root/'results/panel-representations-summary-v3-20261208'
    output.mkdir(exist_ok=False)
    report=dict(status='complete',**source_provenance(root,['array_evidence_audit.py']),
                prototype_sha256=digest(Path(__file__)),parents=[dict(path=str(item.relative_to(root)),sha256=digest(item)) for item in (path,audit_path)],
                selector='Lexicographic programmed codes/listed general bytes, or reverse order; buffer writes/reads break exact ties. No energy-price or quality optimum.',
                selected=selected,comparisons=comparisons,
                limitations=['Signed action vectors are exact differences for recorded witness pairs, not complete physical energy inequalities. Physical bank/control/transistor costs remain absent.',
                             'Raw and producer policies retain different numerical representations; one/two-part envelopes are not task-quality-equivalent measurements.'])
    save_report(output/'report.json',report)
    for row in selected:
        if row['objective']=='program-first':
            a=row['actions']
            print(dict(shape=row['shape'],family=row['family'],layout=row['layout'],B=row['block'],fill=row['fill'],tile=row['tile_windows'],
                       program_MiB=row['program_code_bytes']/2**20,general_MiB=row['listed_general_bytes']/2**20,
                       FP32_add_G=a['fp32_transform_additions']/1e9,INT16_add_G=a['int16_transform_additions']/1e9,
                       code_write_MiB=a['operand_code_buffer_write_bytes']/2**20,
                       code_read_MiB=row['extra_actions']['operand_code_buffer_read_bytes']/2**20,
                       array_payload_MiB=(a['array_lhs_payload_bytes']+a['array_result_payload_bytes'])/2**20),flush=True)


if __name__=='__main__':
    main()
