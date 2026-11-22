import torch
from transformer.landscape_diffusion import LandscapeDiffusion


def test_v_parameterization_roundtrip():
    model=LandscapeDiffusion(width=8,steps=20)
    clean=torch.rand(3,3,64,64)*2-1;noise=torch.randn_like(clean);time=torch.tensor([0,9,19])
    noisy,v=model.corrupt(clean,time,noise);bar=model.alpha_bar[time][:,None,None,None]
    recovered=bar.sqrt()*noisy-(1-bar).sqrt()*v
    assert torch.allclose(clean,recovered,atol=1e-6)


def test_oracle_sampler_recovers_image():
    class Oracle(LandscapeDiffusion):
        def forward(self,x,time,conditions,drop=None):
            bar=self.alpha_bar[time][:,None,None,None]
            clean=torch.full_like(x,.25)
            return (bar.sqrt()*x-clean)/(1-bar).sqrt()
    model=Oracle(width=8,steps=20)
    prediction=model.sample(torch.zeros(1,5,dtype=torch.long),sampling_steps=10,guidance=2.)
    assert torch.allclose(prediction,torch.full_like(prediction,.25),atol=1e-5)


def test_conditions_null_drop_and_gradients():
    torch.set_num_threads(2);model=LandscapeDiffusion(width=8,steps=20)
    torch.nn.init.normal_(model.output.weight,std=.02)
    x=torch.randn(2,3,64,64);time=torch.tensor([1,10]);conditions=torch.tensor([[0,0,0,0,0],[3,2,3,4,5]])
    # The null-conditioning path must be independent of requested labels.
    drop=torch.ones(2,dtype=torch.bool)
    assert torch.equal(model(x,time,conditions,drop),model(x,time,conditions.flip(0),drop))
    assert not torch.allclose(model(x,time,conditions),model(x,time,conditions.flip(0)))
    target=torch.randn_like(x);loss=(model(x,time,conditions)-target).square().mean();loss.backward()
    assert model.output.weight.grad is not None
    assert model.embeddings[4].weight.grad is not None
    assert torch.isfinite(loss)


def test_independent_field_dropout():
    torch.set_num_threads(2);model=LandscapeDiffusion(width=8,steps=20)
    torch.nn.init.normal_(model.output.weight,std=.02)
    x=torch.randn(2,3,64,64);time=torch.tensor([2,10]);c=torch.zeros(2,5,dtype=torch.long)
    changed=c.clone();changed[:,2]=3
    drop=torch.zeros(2,5,dtype=torch.bool);drop[:,2]=True
    assert torch.equal(model(x,time,c,drop),model(x,time,changed,drop))
    assert not torch.allclose(model(x,time,c),model(x,time,changed))
    hidden=torch.ones(2,5,dtype=torch.bool)
    assert torch.equal(model(x,time,c,hidden),model(x,time,c,torch.ones(2,dtype=torch.bool)))


def test_campsite_detail_loss_ignores_ineligible_regions():
    from training.finetune_diffusion_controls import campsite_detail
    clean=torch.zeros(2,3,8,8);noisy=torch.zeros_like(clean);pred=torch.ones_like(clean)
    edit=torch.zeros(2,8,8,dtype=torch.bool);edit[:,2:4,2:4]=True
    bar=torch.tensor([.8,.01]);time=torch.tensor([0,1])
    a,b=campsite_detail(pred,clean,noisy,time,bar,edit,eligible=torch.zeros(2,dtype=torch.bool))
    assert a==0 and b==0
    a,b=campsite_detail(pred,clean,noisy,time,bar,edit)
    assert a>0 and torch.isfinite(b)
