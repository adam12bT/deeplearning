import torch
from transformer.ar_object_inserter import ARObjectInserter


def test_causal_actions_and_outside_preservation():
    torch.set_num_threads(2);torch.manual_seed(7)
    model=ARObjectInserter(torch.rand(16,12),width=32,layers=1,dropout=0.).eval()
    bg=torch.randint(16,(1,32,32));positions=torch.tensor([[700,701,702,732,733,734]])
    obj=torch.tensor([3]);actions=torch.tensor([[16,1,2,16,3,4]])
    first=model(bg,positions,obj,actions)
    changed=actions.clone();changed[:,3:]=5
    second=model(bg,positions,obj,changed)
    torch.testing.assert_close(first[:,:4],second[:,:4],rtol=0,atol=0)
    first.sum().backward()
    assert model.background_encoder[0].weight.grad.abs().sum()>0
    assert model.action_emb.weight.grad.abs().sum()>0
    result=model.insert(bg,positions,obj)
    allowed=torch.zeros((1,1024),dtype=torch.bool).scatter_(1,positions,True).reshape_as(bg)
    assert torch.equal(result[~allowed],bg[~allowed])
    torch.manual_seed(11)
    sampled=model.insert(bg,positions,obj,temperature=.8,top_k=5)
    torch.manual_seed(11)
    repeat=model.insert(bg,positions,obj,temperature=.8,top_k=5)
    assert torch.equal(sampled,repeat)
    assert torch.equal(sampled[~allowed],bg[~allowed])
