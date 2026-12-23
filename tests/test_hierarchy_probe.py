import torch
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from evaluation.test_hierarchical_generation import refill_region


def test_refill_preserves_every_noneditable_token():
    torch.manual_seed(2)
    model=CompositionalTransformer(CompositionalConfig(8,8,(2,2),1,2,8,0.)).eval()
    background=torch.arange(8).reshape(1,8)
    mask=torch.tensor([False,False,True,True,False,True,False,False])
    result=refill_region(model,background,torch.zeros((1,2),dtype=torch.long),mask,top_k=4)
    assert torch.equal(result[:,~mask],background[:,~mask])
    assert result.shape==background.shape and result.min()>=0 and result.max()<8
    empty=refill_region(model,background,torch.zeros((1,2),dtype=torch.long),torch.zeros(8,dtype=torch.bool))
    assert torch.equal(empty,background)
