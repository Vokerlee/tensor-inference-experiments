"""Summarize placement identity separately from graph-route numeric changes."""
import json
from pathlib import Path

root=Path.cwd()
rows=[];raw={};graph=None
for path in sorted((root/'results').glob('cpu-sana-owned-*/report.json')):
    report=json.loads(path.read_text())
    if 'cases' not in report:continue
    assert report['status']=='complete'
    key=(report['crop']['index'],report['crop']['latent_size'])
    control=report['cases'][1];case=report['cases'][2]
    identity=(control['output_identity'],control['quality'],control['issued_vectors'])
    assert key not in raw or raw[key]==identity
    raw[key]=identity
    settings=report['settings']
    owned=[]
    for layer in case['layers']:
        storage=layer['source_storage']
        if 'retained_tensor_bytes' in storage:
            owned.append(dict(layer=layer['layer'],input_shape=layer['input_shape'],**storage,source_payload_ratio=storage['retained_tensor_bytes']/storage['original_bf16_payload_bytes'],source_alone_fits_declared_2mib_argument=storage['retained_tensor_bytes']<=2*1024**2))
    if case['source_graphs'] and graph is None:graph=case['source_graphs'][0]
    policy='fixed-h'+str(settings['headroom']) if settings['observer']=='fixed' else settings['observer']+'-p'+str(settings['tolerance_bits'])
    row=dict(report=str(path.relative_to(root)),crop=report['crop'],policy=policy,route=settings['route_policy'],placement=settings['source_placement'],source_modes={layer['layer']:layer['source_mode'] for layer in case['layers']},quality=case['quality'],output_identity=case['output_identity'],issued_vectors=case['issued_vectors'],two_product_rows=case['two_product_rows'],owned_sources=owned,maximum_rss_kib=report['maximum_rss_kib'])
    if 'previous_report' in report:row.update(previous_report=report['previous_report'],previous_sha256=report['previous_sha256'])
    rows.append(row)
assert len(rows)==22
placement_pairs=0
for row in rows:
    if row['placement']!='writer':continue
    assert len(row['owned_sources'])==3
    comparison=next(r for r in rows if r['report']==row['previous_report'])
    assert comparison['placement']=='consumer'
    for field in ('crop','policy','route','quality','output_identity','issued_vectors','two_product_rows'):
        assert row[field]==comparison[field],field
    placement_pairs+=1
assert placement_pairs==9
frontier=[]
for key,(identity,quality,vectors) in raw.items():
    alternatives=[dict(policy='raw-post8',route='all',quality=quality,issued_vectors=vectors)]
    alternatives += [dict(policy=r['policy'],route=r['route'],quality=r['quality'],issued_vectors=r['issued_vectors']) for r in rows if (r['crop']['index'],r['crop']['latent_size'])==key and r['placement']=='consumer']
    for a in alternatives:
        a['dominated_on_vectors_and_image_mse']=any(b['issued_vectors']<=a['issued_vectors'] and b['quality']['image_mse']<=a['quality']['image_mse'] and (b['issued_vectors']<a['issued_vectors'] or b['quality']['image_mse']<a['quality']['image_mse']) for b in alternatives)
    frontier.append(dict(condition=key[0],latent_size=key[1],rows=alternatives))
# Geometry only, from the independently retained original-size operator contract.
scope_path=root/'results/supported-winograd-schedules-20261206/report.json'
scope=json.loads(scope_path.read_text())
contract=next(c for c in scope['contracts'].values() if 'up_blocks.2.1.conv2' in c['layers'])
s=contract['shape'];raw_bytes=2*s['height']*s['width']*s['channels'];encoded=s['height']*s['width']*((s['channels']+127)//128)*(128+2)
geometry=dict(original_profile_shape=s,original_one_source_bf16_bytes=raw_bytes,one_owned_source_code_tag_bytes=encoded,residual_bf16_plus_owned_source_bytes=raw_bytes+encoded,fits_declared_64mib_general_without_other_data=raw_bytes+encoded<=64*1024**2,scope='shape-only activation inventory, not measured original-resolution quality or a complete execution/tiling schedule')
print(json.dumps(dict(status='complete',rows=rows,placement_pairs_checked=placement_pairs,graph_example=graph,partial_frontiers=frontier,original_profile_geometry=geometry,limitations=['Exact placement pairs change storage representation only; graph-route controls change numerical operators and require independent quality evaluation.', 'Retained payload after writer returns is not allocator peak, total graph memory, physical transfers, target cycles or energy.', 'The source with residual consumers remains BF16; graph routes are derived from supported FX-visible uses, not arbitrary alias analysis.', 'Small-resolution decoder/two reused conditions only; ordinary source geometry at original profile size is not a full-resolution quality result.']),indent=2))
