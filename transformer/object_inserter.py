"""Separate full-background object inserter; does not replace the AR generator."""
import torch
from torch import nn
import torch.nn.functional as F


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU())


class ObjectInserter(nn.Module):
    def __init__(self,codebook,objects=6):
        super().__init__()
        self.register_buffer('codebook',codebook.clone())
        self.object_emb=nn.Embedding(objects,16)
        self.enc1=block(29,48);self.enc2=block(48,96);self.middle=block(96,128)
        self.dec2=block(224,96);self.dec1=block(144,48)
        self.gate=nn.Conv2d(48,1,1)
        self.token_head=nn.Linear(48,len(codebook))

    def forward(self,background,objects,mask):
        n,h,w=background.shape
        rgb=F.embedding(background,self.codebook).permute(0,3,1,2)
        condition=self.object_emb(objects)[:,:,None,None].expand(-1,-1,h,w)
        x=torch.cat([rgb,mask[:,None].float(),condition],dim=1)
        a=self.enc1(x);b=self.enc2(F.avg_pool2d(a,2));c=self.middle(F.avg_pool2d(b,2))
        b=self.dec2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='nearest'),b],dim=1))
        features=self.dec1(torch.cat([F.interpolate(b,size=a.shape[-2:],mode='nearest'),a],dim=1))
        return features.permute(0,2,3,1),self.gate(features).squeeze(1)

    @torch.no_grad()
    def insert(self,background,objects,mask):
        features,gate=self(background,objects,mask)
        edit=(gate.sigmoid()>.5)&mask.bool()
        result=background.clone()
        if edit.any():result[edit]=self.token_head(features[edit]).argmax(-1)
        assert torch.equal(result[~mask.bool()],background[~mask.bool()])
        return result,edit
