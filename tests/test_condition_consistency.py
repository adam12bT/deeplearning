import torch
import json
from torch.utils.data import TensorDataset,DataLoader
from training.condition_consistency import ranking_loss


def test_ranking_rewards_correct_condition_and_has_both_gradients():
    tokens=torch.zeros((1,3),dtype=torch.long)
    mask=torch.tensor([[0.,1.,1.]])
    correct=torch.zeros((1,3,2),requires_grad=True)
    wrong=torch.zeros((1,3,2),requires_grad=True)
    loss,accuracy=ranking_loss(correct,wrong,tokens,mask)
    loss.backward()
    assert correct.grad[0,1,0]<0 and wrong.grad[0,1,0]>0
    assert correct.grad[0,0].abs().sum()==0
    improved=correct.detach().clone();improved[:,:,0]+=2
    lower,accuracy=ranking_loss(improved,wrong.detach(),tokens,mask)
    assert lower<loss and accuracy==1


def test_background_logits_do_not_affect_ranking():
    tokens=torch.zeros((2,4),dtype=torch.long);mask=torch.tensor([[0.,0.,1.,1.]]*2)
    correct=torch.randn(2,4,3);wrong=torch.randn(2,4,3)
    original,_=ranking_loss(correct,wrong,tokens,mask)
    changed=correct.clone();changed[:,:2]=100*torch.randn(2,2,3)
    after,_=ranking_loss(changed,wrong,tokens,mask)
    torch.testing.assert_close(original,after)


def test_counterfactuals_stay_in_the_same_supported_background(tmp_path):
    from training.condition_consistency import prepare
    names=['none','trees','settlement','campsite','igloo','igloo_trees']
    rows=[];datasets={}
    for split in ('train','val'):
        tokens=torch.tensor([[0,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,3]])
        conditions=torch.tensor([[0,0,3,0,o] for o in [0,1,4,5]])
        filenames=[split+str(i) for i in range(4)]
        for i,name in enumerate(filenames):
            rows.append(dict(filename=name,split=split,ground='snow',objects=names[int(conditions[i,4])],
                             matched_group=split,background_seed=77,sky='day',landform='plains',water='none'))
        torch.save(dict(tokens=tokens,conditions=conditions,filenames=filenames),tmp_path/f'{split}_tokens.pt')
        datasets[split]=TensorDataset(tokens,conditions,torch.ones(4,4),torch.zeros(4,dtype=torch.long))
    (tmp_path/'tokenizer.json').write_text(json.dumps(dict(dataset_root=str(tmp_path))))
    (tmp_path/'schema.json').write_text(json.dumps(dict(split_unit='matched_background_group',condition_names=dict(objects=names))))
    (tmp_path/'manifest.json').write_text(json.dumps(rows))
    result=prepare(tmp_path,datasets)
    for dataset in result.values():
        original=dataset.tensors[1];negative=dataset.tensors[5]
        assert torch.equal(original[:,:4],negative[:,:4])
        assert (original[:,4]!=negative[:,4]).all()
        assert set(negative[:,4].tolist()) <= {0,1,4,5}
        assert torch.equal(dataset.tensors[4],torch.tensor([[0.,1.,1.,1.]]*4))


def test_real_training_step_with_auxiliary_loss():
    from transformer.compositional import CompositionalConfig,CompositionalTransformer
    from training.train_compositional import run_epoch
    model=CompositionalTransformer(CompositionalConfig(8,4,(2,2,2,2,2),1,2,8,0.))
    tokens=torch.randint(8,(2,4));conditions=torch.zeros((2,5),dtype=torch.long)
    negatives=conditions.clone();negatives[:,4]=1
    data=TensorDataset(tokens,conditions,torch.ones(2,4),torch.zeros(2,dtype=torch.long),torch.ones(2,4),negatives)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
    before=model.condition_emb[4].weight.detach().clone()
    loss=run_epoch(model,DataLoader(data,batch_size=2),torch.device('cpu'),optimizer,
                   torch.amp.GradScaler('cuda',enabled=False),scheduler,consistency_weight=.1)
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before,model.condition_emb[4].weight)
