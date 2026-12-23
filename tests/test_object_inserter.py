import torch
from transformer.object_inserter import ObjectInserter
from training.train_object_inserter import campsite_window


def test_fixed_size_campsite_window_contains_target_under_jitter():
    edit=torch.zeros((32,32),dtype=torch.bool);edit[24:31,10:19]=True
    masks=[]
    for jitter in (0,17,127,9999):
        mask=campsite_window(edit,jitter)
        assert mask.sum()==120
        assert not (edit&~mask).any()
        masks.append(mask)
    assert any(not torch.equal(masks[0],mask) for mask in masks[1:])


def test_editor_receives_background_and_preserves_outside_mask():
    torch.set_num_threads(2);torch.manual_seed(2)
    model=ObjectInserter(torch.rand(32,12)).eval()
    bg=torch.randint(32,(2,32,32));objects=torch.tensor([3,4])
    mask=torch.zeros_like(bg,dtype=torch.bool);mask[:,22:30,9:23]=True
    features,gate=model(bg,objects,mask)
    assert features.shape==(2,32,32,48) and gate.shape==(2,32,32)
    loss=model.token_head(features[mask]).square().mean()+gate.square().mean()
    loss.backward()
    assert model.object_emb.weight.grad[3].abs().sum()>0
    assert model.enc1[0].weight.grad.abs().sum()>0
    output,edits=model.insert(bg,objects,mask)
    assert torch.equal(output[~mask],bg[~mask])
    empty=torch.zeros_like(mask)
    unchanged,_=model.insert(bg,objects,empty)
    assert torch.equal(unchanged,bg)
