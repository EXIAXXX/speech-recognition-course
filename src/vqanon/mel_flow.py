"""Conditional residual Mel flow; an auxiliary alternative to point regression.

Targets occur only in the training objective, never in sample_flow(). Eight
Euler steps through a radius15 velocity field have radius120; use128 frames
of context if comparing cropped generation with a full utterance.
"""
import math
import torch
import torch.nn.functional as F
from torch import nn


class FlowBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.conv=nn.Conv1d(width,width*2,3,padding=dilation,dilation=dilation)
        self.out=nn.Conv1d(width,width,1)
    def forward(self,value,condition,time):
        gate,signal=self.conv(value+condition+time).chunk(2,dim=1)
        return (value+self.out(gate.sigmoid()*signal.tanh()))/math.sqrt(2)


class ResidualMelFlow(nn.Module):
    def __init__(self,width=192,code_dim=256,speaker_dim=192,noise_scale=.35):
        super().__init__()
        self.input=nn.Conv1d(128,width,1)
        self.condition=nn.Conv1d(128+code_dim+4+speaker_dim+64,width,1)
        self.time=nn.Sequential(nn.Linear(64,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList([FlowBlock(width,d) for d in [1,2,4,8]])
        self.output=nn.Conv1d(width,128,1)
        self.register_buffer('frequencies',torch.exp(torch.linspace(0,math.log(1000),32)))
        self.register_buffer('pitch_centers',torch.linspace(math.log(50),math.log(600),64)[None,:,None])
        self.register_buffer('noise_scale',torch.tensor(noise_scale))
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,residual,t,base,codes,pro,speaker):
        radial=torch.exp(-.5*((pro[:,:1]*6-self.pitch_centers)/.055).square())*pro[:,3:4]
        conditions=torch.cat((base,codes,pro,speaker[:,:,None].expand(-1,-1,base.size(-1)),radial),dim=1)
        condition=self.condition(conditions)
        angle=t[:,None]*self.frequencies[None]*2*math.pi
        time=self.time(torch.cat((angle.sin(),angle.cos()),dim=1))[:,:,None]
        value=self.input(residual)
        for block in self.blocks:value=block(value,condition,time)
        return self.output(F.silu(value))


def flow_training_loss(model,base,codes,pro,speaker,target,context=128):
    noise=torch.randn_like(target)*model.noise_scale
    endpoint=target-base
    t=torch.rand(base.size(0),device=base.device)
    current=(1-t[:,None,None])*noise+t[:,None,None]*endpoint
    velocity=model(current,t,base,codes,pro,speaker)
    error=(velocity-(endpoint-noise)).square()
    if context:error=error[:,:,context:-context]
    return error.mean()


@torch.inference_mode()
def sample_flow(model,base,codes,pro,speaker,noise=None,seed=223,steps=8):
    if not 1<=steps<=8:raise ValueError('Validated Euler sampling uses1..8 steps')
    if noise is None:
        generator=torch.Generator(device=base.device).manual_seed(seed)
        noise=torch.randn(base.shape,device=base.device,dtype=base.dtype,generator=generator)*model.noise_scale
    if noise.shape!=base.shape:raise ValueError('Noise shape must match normalized base')
    value=noise.clone()
    for step in range(steps):
        t=base.new_full((base.size(0),),step/steps)
        value=value+model(value,t,base,codes,pro,speaker)/steps
    return base+value
