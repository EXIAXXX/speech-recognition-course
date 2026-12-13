"""Actual NSF reconstruction from source features; no true target Mel argument."""
import math
import torch
import torch.nn.functional as F
from .common import load_tensor_file
from .model import ContentEncoder
from .nsf_acoustics import NsfAcousticHead,HarmonicNsfAcousticHead
from .nsf_control import nsf_frame_count,nsf_conditions,sample_nsf,MODEL_SHA256


def load_nsf_acoustics(checkpoint,device):
    saved=load_tensor_file(checkpoint)
    assert saved['schema']=='nsf_acoustics_v1' and saved['vocoder_sha256']==MODEL_SHA256
    content=ContentEncoder(80,saved['config']['model']).to(device).eval().requires_grad_(False)
    content.load_state_dict(saved['content'],strict=True)
    head_type=HarmonicNsfAcousticHead if saved['head_kind']=='nsf128_harmonic_f0_v1' else NsfAcousticHead
    head=head_type(content_dim=saved['config']['model']['code_dim']).to(device).eval().requires_grad_(False)
    head.load_state_dict(saved['head'],strict=True)
    return content,head,saved['target_mean'].to(device),saved['target_std'].to(device)


@torch.inference_mode()
def predict_nsf(content,head,mean,std,data,semitones=0.):
    device=mean.device
    samples=data['mel'].size(-1)*160
    frames=nsf_frame_count(samples)
    source=data['mel'].to(device)[None]
    if source.size(-1)%2:source=F.pad(source,(0,1),mode='replicate')
    codes,_,_=content(source)
    # Cache precision is part of the declared18 recipe, reproduced at inference.
    codes=sample_nsf(codes[0],320,frames,source_offset16=80.).half().float()
    features={k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()}
    pro,f0=nsf_conditions(features,frames)
    if semitones:
        factor=2**(semitones/12)
        pro=pro.clone();pro[0]+=(pro[3]>0).to(pro)*(math.log(factor)/6)
        f0=f0*factor
    predicted=(head(codes[None],pro[None],features['speaker'][None])*std+mean)[0]
    return predicted.clamp_min(math.log(1e-5)),f0,samples,{'codes':codes,'pro':pro}
