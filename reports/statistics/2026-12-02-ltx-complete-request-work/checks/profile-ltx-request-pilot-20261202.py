"""Local config-only complete LTX request work gate; no weights or energy model."""
import inspect
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).parent
EXPERIMENTS=ROOT.parents[1]/'code/tensor-inference-experiments'
sys.path.insert(0,str(EXPERIMENTS/'scripts'))
import torch
from diffusers import AutoencoderKLLTXVideo,LTXPipeline,LTXVideoTransformer3DModel
from transformers import T5Config,T5EncoderModel
from profile_generative_decoders import inventory
from array_evidence_audit import digest

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    checkpoint=Path.home()/'.cache/huggingface/hub/models--Lightricks--LTX-Video-0.9.7-dev/snapshots/2101082f5eb5540770a2df43747feadb6f69b889'
    out=ROOT/'ltx-request-meta-pilot-20261202';out.mkdir(exist_ok=False)
    config={name:json.loads((checkpoint/name).read_text()) for name in ('vae/config.json','transformer/config.json','text_encoder/config.json')}
    installed={name:dict(file=Path(inspect.getfile(cls)).name,sha256=digest(Path(inspect.getfile(cls)))) for name,cls in [('vae',AutoencoderKLLTXVideo),('transformer',LTXVideoTransformer3DModel),('pipeline',LTXPipeline),('text_encoder',T5EncoderModel)]}
    report=dict(status='running',script_sha256=digest(Path(__file__)),experiments_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EXPERIMENTS,text=True).strip(),config_sha256={name:digest(checkpoint/name) for name in config},installed_sources=installed,configuration=config,pipeline_signature=str(inspect.signature(LTXPipeline.__call__)),dtype='BF16 meta',prompt_tokens=128,weights_loaded=False,scopes=[],limitations=['Shape-only dense matrix/convolution mathematical work, NOT energy, latency or memory transfers','Native encode not part of text-to-video; all request profiles use decoder only','Tokenization, vector/nonlinear/lookup/scheduler work excluded','Guidance2 counts the actual doubled denoiser batch; masks do not imply sparse-kernel work elision'])
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        with torch.device('meta'):
            text_config=T5Config.from_dict(config['text_encoder/config.json']);text_config._attn_implementation='eager'
            text=T5EncoderModel(text_config).eval().requires_grad_(False).to(dtype=torch.bfloat16)
            ids=torch.ones(1,128,dtype=torch.long);mask=torch.ones(1,128,dtype=torch.long)
            text_work=inventory(text,lambda:text(input_ids=ids,attention_mask=mask,return_dict=False)[0])
            report['text_encoder_one_prompt']=text_work;report['text_parameter_elements']=sum(p.numel() for p in text.parameters());save();print('TEXT',text_work['matrix_and_convolution_macs'],flush=True)
            del text
            vae=AutoencoderKLLTXVideo.from_config(config['vae/config.json']).eval().requires_grad_(False).to(dtype=torch.bfloat16)
            denoiser=LTXVideoTransformer3DModel.from_config(config['transformer/config.json']).eval().requires_grad_(False).to(dtype=torch.bfloat16)
            report['denoiser_parameter_elements']=sum(p.numel() for p in denoiser.parameters())
            for frames,height,width in [(9,128,128),(9,256,256),(161,512,704)]:
                shape=(1,128,(frames-1)//8+1,height//32,width//32)
                latent=torch.empty(shape,dtype=torch.bfloat16)
                decoder=inventory(vae,lambda:vae.decode(latent,temb=torch.zeros(1),return_dict=False)[0])
                tokens=shape[2]*shape[3]*shape[4]
                for guidance_batch in (1,2):
                    packed=torch.empty(guidance_batch,tokens,128,dtype=torch.bfloat16)
                    prompt=torch.empty(guidance_batch,128,4096,dtype=torch.bfloat16)
                    timestep=torch.ones(guidance_batch)
                    prompt_mask=torch.ones(guidance_batch,128)
                    work=inventory(denoiser,lambda:denoiser(packed,prompt,timestep,prompt_mask,num_frames=shape[2],height=shape[3],width=shape[4],rope_interpolation_scale=(8/25,32,32),return_dict=False)[0])
                    row=dict(frames=frames,height=height,width=width,latent_shape=list(shape),denoiser_guidance_batch=guidance_batch,text_prompt_calls=guidance_batch,decoder=decoder,denoiser_one_call=work,step_cases=[])
                    for steps in (1,2,4,8,50):
                        total=decoder['matrix_and_convolution_macs']+steps*work['matrix_and_convolution_macs']+guidance_batch*text_work['matrix_and_convolution_macs']
                        row['step_cases'].append(dict(steps=steps,cold_prompt_request_macs=total,decoder_mac_fraction=decoder['matrix_and_convolution_macs']/total))
                    report['scopes'].append(row);save();print('SCOPE',frames,height,width,guidance_batch,work['matrix_and_convolution_macs'],[(x['steps'],x['decoder_mac_fraction']) for x in row['step_cases']],flush=True)
        report['status']='complete';save();print('COMPLETE',flush=True)
    except Exception as error:
        report.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));save();raise

if __name__=='__main__':main()
