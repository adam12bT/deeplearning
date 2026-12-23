"""Detailed layout renderer with neutral texture hints and material-relative banks."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from transformer.layout_terrain import LayoutTerrain


def bank_masks(water,dry):
    # Replicate padding avoids drawing an artificial bank across a river mouth.
    padded=F.pad(water,(1,1,1,1),mode='replicate')
    eroded=-F.max_pool2d(-padded,3,1)
    dilated=F.max_pool2d(padded,3,1)
    inside=(water-eroded).clamp(0,1)
    outside=(dilated-water).clamp(0,1)*dry
    return inside,outside


class DetailedTerrain(LayoutTerrain):
    def __init__(self,width=48):
        super().__init__(width)
        self.ground_head[0]=nn.Conv2d(25,width,3,padding=1)
        self.water_residual=nn.Sequential(nn.Conv2d(14,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,1))
        nn.init.zeros_(self.water_residual[-1].weight);nn.init.zeros_(self.water_residual[-1].bias)
        self.bank_blend=nn.Embedding(4,1);nn.init.constant_(self.bank_blend.weight,math.log(.1/.9))
        self.bank_tint=nn.Embedding(4,3);nn.init.zeros_(self.bank_tint.weight)
    def warm_start(self,parent):
        state=parent.state_dict();weight=state['ground_head.0.weight']
        expanded=torch.zeros_like(self.ground_head[0].weight);expanded[:,:21]=weight
        state['ground_head.0.weight']=expanded
        result=self.load_state_dict(state,strict=False)
        assert all(k.startswith(('water_residual.','bank_blend.','bank_tint.')) for k in result.missing_keys)
        assert not result.unexpected_keys
    def layers(self,canonical_dry,canonical_water,water,sky,ground,detail):
        n,_,h,w=canonical_dry.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=sky.device),torch.linspace(-1,1,w,device=sky.device),indexing='ij')
        coords=torch.stack((xx,yy))[None].expand(n,-1,-1,-1)
        lighting=self.sky(sky)[:,:,None,None].expand(n,-1,h,w);material=self.ground(ground)[:,:,None,None].expand(n,-1,h,w)
        ground_rgb=self.ground_head(torch.cat((canonical_dry,coords,lighting,material,detail),1))
        inputs=torch.cat((canonical_water,water,coords,lighting),1)
        # RGB canonical context is already part of this controlled rendering task.
        water_rgb=torch.tanh(torch.atanh(canonical_water.clamp(-.99999,.99999))+self.water_residual(inputs))
        return ground_rgb,water_rgb
    def forward(self,canonical_dry,canonical_water,dry,water,sky,ground,detail):
        ground_rgb,water_rgb=self.layers(canonical_dry,canonical_water,water,sky,ground,detail)
        inside,outside=bank_masks(water,dry);banks=(inside+outside).clamp(0,1)
        blend=self.bank_blend(sky).sigmoid()[:,:,None,None]*.3
        tint=self.bank_tint(sky).tanh()[:,:,None,None]*.08
        bank_rgb=(ground_rgb*(1-blend)+water_rgb*blend+tint).clamp(-1,1)
        result=torch.where(water.bool(),water_rgb,torch.where(dry.bool(),ground_rgb,canonical_dry))
        return torch.where(banks.bool(),bank_rgb,result)
