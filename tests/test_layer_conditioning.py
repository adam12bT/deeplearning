import torch
from transformer.compositional import CompositionalConfig, CompositionalTransformer


def test_zero_start_and_condition_gradients():
    torch.manual_seed(41)
    config = dict(vocab_size=13,block_size=8,condition_sizes=(2,2,2,2,2),n_layer=2,n_head=2,n_embd=8,dropout=0.)
    parent = CompositionalTransformer(CompositionalConfig(**config)).eval()
    model = CompositionalTransformer(CompositionalConfig(**config,layer_conditioning=True)).eval()
    model.load_state_dict(parent.state_dict(),strict=False)
    tokens = torch.randint(13,(2,8))
    conditions = torch.tensor([[0]*5,[1]*5])
    expected,_ = parent(tokens,conditions)
    actual,loss = model(tokens,conditions)
    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    loss.backward()
    for projection in model.condition_projections:
        assert projection.weight.grad.abs().sum()>0
    with torch.no_grad():
        model.condition_projections[0].weight.add_(.1*model.condition_projections[0].weight.grad)
    changed,_ = model(tokens,conditions)
    assert not torch.equal(changed,actual)


def test_future_tokens_do_not_change_previous_predictions():
    model = CompositionalTransformer(CompositionalConfig(13,8,(2,2,2,2,2),2,2,8,0.,True)).eval()
    for projection in model.condition_projections:
        torch.nn.init.normal_(projection.weight,std=.1)
    tokens = torch.randint(13,(1,8)); conditions = torch.zeros((1,5),dtype=torch.long)
    first,_ = model(tokens,conditions)
    changed = tokens.clone(); changed[:,4:] = (changed[:,4:]+1)%13
    second,_ = model(changed,conditions)
    torch.testing.assert_close(first[:,:5],second[:,:5],rtol=0,atol=0)
