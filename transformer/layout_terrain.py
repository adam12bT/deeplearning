"""Explicit layout rendering: learned ground/water appearance, supplied geometry."""
import torch
from torch import nn


class LayoutTerrain(nn.Module):
    def __init__(self,width=48):
        super().__init__();self.ground=nn.Embedding(4,8);self.sky=nn.Embedding(4,8)
        def head(channels):return nn.Sequential(nn.Conv2d(channels,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,3,1),nn.Tanh())
        self.ground_head=head(21);self.water_head=head(14)
    def layers(self,canonical_dry,canonical_water,water,sky,ground):
        n,_,h,w=canonical_dry.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=sky.device),torch.linspace(-1,1,w,device=sky.device),indexing='ij')
        coords=torch.stack((xx,yy))[None].expand(n,-1,-1,-1)
        lighting=self.sky(sky)[:,:,None,None].expand(n,-1,h,w)
        material=self.ground(ground)[:,:,None,None].expand(n,-1,h,w)
        # No river input in ground rendering: snowy material is learned on dry
        # layouts, then applied to the same surfaces after a water mask is supplied.
        ground_rgb=self.ground_head(torch.cat((canonical_dry,coords,lighting,material),1))
        # Crucially, ground-style labels cannot affect water appearance.
        water_rgb=self.water_head(torch.cat((canonical_water,water,coords,lighting),1))
        return ground_rgb,water_rgb
    def forward(self,canonical_dry,canonical_water,dry,water,sky,ground):
        ground_rgb,water_rgb=self.layers(canonical_dry,canonical_water,water,sky,ground)
        return torch.where(water.bool(),water_rgb,torch.where(dry.bool(),ground_rgb,canonical_dry))
