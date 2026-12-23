"""Small pixel-space conditional DDPM; no visual tokenizer in this stage."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class ConditionedBlock(nn.Module):
    def __init__(self,input_width,width,condition_width=128):
        super().__init__()
        self.norm1=nn.GroupNorm(8,input_width) if input_width%8==0 else nn.Identity()
        self.conv1=nn.Conv2d(input_width,width,3,padding=1)
        self.norm2=nn.GroupNorm(8,width)
        self.condition=nn.Linear(condition_width,width*2)
        self.conv2=nn.Conv2d(width,width,3,padding=1)
        self.skip=nn.Conv2d(input_width,width,1) if input_width!=width else nn.Identity()

    def forward(self,x,condition):
        h=self.conv1(F.silu(self.norm1(x)))
        scale,shift=self.condition(condition).chunk(2,dim=1)
        h=F.silu(self.norm2(h)*(1+scale[:,:,None,None])+shift[:,:,None,None])
        return self.skip(x)+self.conv2(h)


class DiffusionInserter(nn.Module):
    def __init__(self,steps=100,width=32):
        super().__init__();self.steps=steps;self.width=width
        self.time_mlp=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,128))
        self.object_emb=nn.Embedding(6,128)
        self.input=nn.Conv2d(7,width,3,padding=1)
        self.enc1=ConditionedBlock(width,width)
        self.enc2=ConditionedBlock(width,width*2)
        self.middle=ConditionedBlock(width*2,width*3)
        self.dec2=ConditionedBlock(width*5,width*2)
        self.dec1=ConditionedBlock(width*3,width)
        self.output=nn.Conv2d(width,3,3,padding=1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        grid=torch.linspace(0,1,steps+1,dtype=torch.float64)
        cumulative=torch.cos((grid+.008)/1.008*math.pi/2).square()
        cumulative=cumulative/cumulative[0]
        beta=(1-cumulative[1:]/cumulative[:-1]).clamp(.0001,.999).float()
        alpha=1-beta;bar=alpha.cumprod(0);previous=torch.cat([torch.ones(1),bar[:-1]])
        self.register_buffer('alpha_bar',bar)
        self.register_buffer('posterior_variance',beta*(1-previous)/(1-bar))
        self.register_buffer('posterior_x0',beta*previous.sqrt()/(1-bar))
        self.register_buffer('posterior_xt',(1-previous)*alpha.sqrt()/(1-bar))

    def forward(self,noisy,background,mask,objects,time):
        frequency=torch.exp(-math.log(10000)*torch.arange(32,device=time.device)/31)
        angle=time.float()[:,None]*frequency[None]
        condition=self.time_mlp(torch.cat([angle.sin(),angle.cos()],dim=1))+self.object_emb(objects)
        a=self.enc1(self.input(torch.cat([noisy,background,mask[:,None].float()],dim=1)),condition)
        b=self.enc2(F.avg_pool2d(a,2),condition)
        c=self.middle(F.avg_pool2d(b,2),condition)
        b=self.dec2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='nearest'),b],dim=1),condition)
        a=self.dec1(torch.cat([F.interpolate(b,size=a.shape[-2:],mode='nearest'),a],dim=1),condition)
        return self.output(F.silu(a))

    def corrupt(self,target,background,mask,time,noise):
        bar=self.alpha_bar[time][:,None,None,None]
        return torch.where(mask[:,None],bar.sqrt()*target+(1-bar).sqrt()*noise,background)

    @torch.no_grad()
    def sample(self,background,mask,objects,seed):
        self.eval();generator=torch.Generator(device=background.device).manual_seed(seed)
        x=torch.where(mask[:,None],torch.randn(background.shape,device=background.device,generator=generator),background)
        for step in reversed(range(self.steps)):
            time=torch.full((len(x),),step,device=x.device,dtype=torch.long)
            epsilon=self(x,background,mask,objects,time)
            bar=self.alpha_bar[step]
            x0=((x-(1-bar).sqrt()*epsilon)/bar.sqrt()).clamp(-1,1)
            mean=self.posterior_x0[step]*x0+self.posterior_xt[step]*x
            if step:
                mean=mean+self.posterior_variance[step].sqrt()*torch.randn(x.shape,device=x.device,generator=generator)
            x=torch.where(mask[:,None],mean,background)
        assert torch.equal(x.masked_select(~mask[:,None]),background.masked_select(~mask[:,None]))
        return x.clamp(-1,1)
