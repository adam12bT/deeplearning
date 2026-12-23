"""Whole-image conditional cosine v-prediction diffusion at native 64x64."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from transformer.diffusion_inserter import ConditionedBlock


class SpatialAttention(nn.Module):
    def __init__(self,width):
        super().__init__();self.norm=nn.GroupNorm(8,width);self.qkv=nn.Conv1d(width,width*3,1);self.out=nn.Conv1d(width,width,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x):
        n,c,h,w=x.shape;q,k,v=self.qkv(self.norm(x).flatten(2)).chunk(3,1)
        def heads(t):return t.reshape(n,4,c//4,h*w).transpose(2,3)
        value=F.scaled_dot_product_attention(heads(q),heads(k),heads(v))
        return x+self.out(value.transpose(2,3).reshape(n,c,h*w)).reshape(n,c,h,w)


class LandscapeDiffusion(nn.Module):
    def __init__(self,width=48,steps=1000,condition_sizes=(4,3,4,5,6)):
        super().__init__();self.width=width;self.steps=steps;self.condition_sizes=tuple(condition_sizes)
        self.time=nn.Sequential(nn.Linear(64,256),nn.SiLU(),nn.Linear(256,256))
        self.embeddings=nn.ModuleList([nn.Embedding(n+1,256) for n in condition_sizes])
        self.condition=nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Linear(256,256))
        self.input=nn.Conv2d(5,width,3,padding=1)
        self.enc=nn.ModuleList();previous=width
        for mult in (1,2,3,4):
            self.enc.append(nn.ModuleList([ConditionedBlock(previous,width*mult,256),ConditionedBlock(width*mult,width*mult,256)]));previous=width*mult
        self.middle=nn.ModuleList([ConditionedBlock(width*4,width*4,256),SpatialAttention(width*4),ConditionedBlock(width*4,width*4,256)])
        self.dec=nn.ModuleList()
        for mult in (3,2,1):
            self.dec.append(nn.ModuleList([ConditionedBlock(previous+width*mult,width*mult,256),ConditionedBlock(width*mult,width*mult,256)]));previous=width*mult
        self.norm=nn.GroupNorm(8,width);self.output=nn.Conv2d(width,3,3,padding=1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        grid=torch.linspace(0,1,steps+1,dtype=torch.float64)
        bar=torch.cos((grid+.008)/1.008*math.pi/2).square();bar=bar/bar[0]
        beta=(1-bar[1:]/bar[:-1]).clamp(.0001,.999).float()
        self.register_buffer('alpha_bar',(1-beta).cumprod(0))
    def forward(self,x,time,conditions,drop=None):
        if drop is not None and (drop.dtype!=torch.bool or tuple(drop.shape) not in ((len(x),),(len(x),len(self.condition_sizes)))):
            raise ValueError('drop must be bool [batch] or [batch, condition fields]')
        frequency=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/31)
        angle=time.float()[:,None]*frequency[None]
        cond=torch.zeros((len(x),256),device=x.device)
        for i,embedding in enumerate(self.embeddings):
            ids=conditions[:,i]
            if drop is not None:
                hidden=drop if drop.ndim==1 else drop[:,i]
                ids=torch.where(hidden,self.condition_sizes[i],ids)
            cond=cond+embedding(ids)
        context=self.time(torch.cat((angle.sin(),angle.cos()),1))+self.condition(cond/math.sqrt(5))
        yy,xx=torch.meshgrid(torch.linspace(-1,1,64,device=x.device),torch.linspace(-1,1,64,device=x.device),indexing='ij')
        x=self.input(torch.cat((x,torch.stack((xx,yy))[None].expand(len(x),-1,-1,-1)),1));skips=[]
        for i,(a,b) in enumerate(self.enc):
            if i:x=F.avg_pool2d(x,2)
            x=b(a(x,context),context);skips.append(x)
        x=self.middle[2](self.middle[1](self.middle[0](x,context)),context)
        for (a,b),skip in zip(self.dec,reversed(skips[:-1])):
            x=F.interpolate(x,size=skip.shape[-2:],mode='nearest');x=b(a(torch.cat((x,skip),1),context),context)
        return self.output(F.silu(self.norm(x)))
    def corrupt(self,clean,time,noise):
        a=self.alpha_bar[time][:,None,None,None]
        return a.sqrt()*clean+(1-a).sqrt()*noise,a.sqrt()*noise-(1-a).sqrt()*clean
    @torch.inference_mode()
    def sample(self,conditions,seed=754301,sampling_steps=100,guidance=2.):
        self.eval();generator=torch.Generator(device=conditions.device).manual_seed(seed)
        x=torch.randn((len(conditions),3,64,64),device=conditions.device,generator=generator)
        times=torch.linspace(self.steps-1,0,sampling_steps).round().long().unique_consecutive().tolist()
        for index,t in enumerate(times):
            time=torch.full((len(x),),t,device=x.device,dtype=torch.long)
            if guidance==1:v=self(x,time,conditions)
            else:
                both=self(torch.cat((x,x)),torch.cat((time,time)),torch.cat((conditions,conditions)),torch.cat((torch.zeros(len(x),dtype=torch.bool,device=x.device),torch.ones(len(x),dtype=torch.bool,device=x.device))))
                conditional,unconditional=both.chunk(2);v=unconditional+guidance*(conditional-unconditional)
            a=self.alpha_bar[t];clean=(a.sqrt()*x-(1-a).sqrt()*v).clamp(-1,1)
            if index==len(times)-1:x=clean
            else:
                epsilon=(x-a.sqrt()*clean)/(1-a).sqrt()
                next_a=self.alpha_bar[times[index+1]];x=next_a.sqrt()*clean+(1-next_a).sqrt()*epsilon
        return x.clamp(-1,1)
