"""Full-background encoder and causal, copy-aware region decoder."""
import torch
from torch import nn
import torch.nn.functional as F


class ARObjectInserter(nn.Module):
    def __init__(self,codebook,width=128,layers=2,dropout=.1):
        super().__init__()
        self.register_buffer('codebook',codebook.clone())
        self.width=width;self.layers=layers;self.dropout=dropout
        self.copy_id=len(codebook);self.bos_id=self.copy_id+1
        self.background_encoder=nn.Sequential(
            nn.Conv2d(13,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,width,3,padding=1),nn.GELU(),nn.AvgPool2d(4))
        self.memory_pos=nn.Parameter(torch.randn(1,64,width)*.02)
        self.row=nn.Embedding(32,width);self.col=nn.Embedding(32,width)
        self.object_emb=nn.Embedding(6,width)
        self.action_emb=nn.Embedding(len(codebook)+2,width)
        self.local_background=nn.Linear(12,width)
        layer=nn.TransformerDecoderLayer(width,4,width*4,dropout,batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,layers,norm=nn.LayerNorm(width))
        self.head=nn.Linear(width,len(codebook)+1)

    def encode(self,background,positions):
        n=background.shape[0]
        mask=torch.zeros((n,1024),device=background.device)
        mask.scatter_(1,positions,1.)
        rgb=F.embedding(background,self.codebook).permute(0,3,1,2)
        memory=self.background_encoder(torch.cat([rgb,mask.reshape(n,1,32,32)],dim=1))
        return memory.flatten(2).transpose(1,2)+self.memory_pos

    def decode(self,background,positions,objects,previous,memory):
        length=previous.shape[1]
        position=positions[:,:length]
        bg_tokens=background.flatten(1).gather(1,position)
        query=(self.action_emb(previous)+self.row(position//32)+self.col(position%32)
               +self.object_emb(objects)[:,None]+self.local_background(F.embedding(bg_tokens,self.codebook)))
        causal=torch.ones((length,length),device=query.device,dtype=torch.bool).triu(1)
        return self.head(self.decoder(query,memory,tgt_mask=causal))

    def forward(self,background,positions,objects,actions):
        previous=torch.cat([torch.full_like(actions[:,:1],self.bos_id),actions[:,:-1]],dim=1)
        return self.decode(background,positions,objects,previous,self.encode(background,positions))

    @torch.no_grad()
    def insert(self,background,positions,objects,temperature=None,top_k=20):
        self.eval();memory=self.encode(background,positions)
        previous=torch.full((len(background),1),self.bos_id,device=background.device,dtype=torch.long)
        result=background.clone().flatten(1)
        for step in range(positions.shape[1]):
            logits=self.decode(background,positions,objects,previous,memory)[:,-1]
            if temperature is None:
                action=logits.argmax(-1)
            else:
                if temperature<=0:raise ValueError('Positive temperature required')
                logits=logits/temperature
                cutoff=logits.topk(min(top_k,logits.shape[-1])).values[:,-1:]
                action=torch.multinomial(torch.softmax(logits.masked_fill(logits<cutoff,-float('inf')),dim=-1),1).squeeze(1)
            destination=positions[:,step:step+1]
            old=result.gather(1,destination).squeeze(1)
            value=torch.where(action==self.copy_id,old,action)
            result.scatter_(1,destination,value[:,None])
            previous=torch.cat([previous,action[:,None]],dim=1)
        allowed=torch.zeros_like(result,dtype=torch.bool).scatter_(1,positions,True)
        assert torch.equal(result[~allowed],background.flatten(1)[~allowed])
        return result.reshape_as(background)
