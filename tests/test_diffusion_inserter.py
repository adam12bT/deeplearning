import torch
from transformer.diffusion_inserter import DiffusionInserter
from training.train_diffusion_inserter import background_preservation,foreground_fidelity


def test_sampler_recovers_clean_target_with_oracle_noise_predictor():
    # Oracle sees a known target only in this mathematical unit test.
    # Production denoisers never receive it during sampling.
    model=DiffusionInserter(steps=100,width=8)
    torch.manual_seed(27)
    bg=torch.rand(1,3,64,64)*1.6-.8
    target=torch.randint(16,240,bg.shape).float()/127.5-1
    mask=torch.zeros(1,64,64,dtype=torch.bool);mask[:,40:60,20:44]=True
    def oracle(noisy,background,region,objects,time):
        bar=model.alpha_bar[time][:,None,None,None]
        return (noisy-bar.sqrt()*target)/(1-bar).sqrt()
    model.forward=oracle
    result=model.sample(bg,mask,torch.tensor([3]),seed=17)
    # Float32 posterior coefficients introduce tiny (~0.002/255) roundoff;
    # require exact reconstruction after the actual RGB output conversion.
    torch.testing.assert_close(result.masked_select(mask[:,None]),target.masked_select(mask[:,None]),atol=2e-5,rtol=0)
    assert torch.equal(((result+1)*127.5).round().masked_select(mask[:,None]),
                       ((target+1)*127.5).round().masked_select(mask[:,None]))
    assert torch.equal(result.masked_select(~mask[:,None]),bg.masked_select(~mask[:,None]))


def test_separate_tent_penalty_is_not_dominated_by_distant_fire():
    target=torch.zeros(1,3,12,12);target[:,:,3:6,7:10]=.25
    tent=torch.zeros(1,12,12,dtype=torch.bool);tent[:,3:6,7:10]=True
    mask=torch.ones_like(tent);time=torch.tensor([0]);alpha=torch.tensor([.8])
    fire_error=target.clone();fire_error[:,:,8:10,1:3]=1
    pixels,edges=foreground_fidelity(fire_error,target,mask,tent,time,alpha)
    assert pixels==0 and edges==0
    tent_error=target.clone();tent_error[:,:,3:6,7:10]=0;tent_error.requires_grad_()
    pixels,edges=foreground_fidelity(tent_error,target,mask,tent,time,alpha)
    assert pixels>0 and edges>0
    (pixels+edges).backward()
    assert tent_error.grad[:,:,3:6,7:10].abs().sum()>0


def test_foreground_loss_penalizes_wrong_edge_direction_and_not_known_pixels():
    target=torch.zeros(1,3,8,8);target[:,:,3:5,3:5]=.7
    edit=target.abs().sum(1)>0;mask=torch.zeros_like(edit);mask[:,1:7,1:7]=True
    time=torch.tensor([0]);alpha=torch.tensor([.8])
    p,g=foreground_fidelity(target,target,mask,edit,time,alpha)
    assert p==0 and g==0
    inverted=-target.clone().requires_grad_()
    p,g=foreground_fidelity(inverted,target,mask,edit,time,alpha)
    assert p>0 and g>0 # equal edge magnitude with wrong direction must fail
    (p+g).backward()
    outside=target.clone();outside[:,:,0,:]=1
    p,g=foreground_fidelity(outside,target,mask,edit,time,alpha)
    assert p==0 and g==0
    p,g=foreground_fidelity(-target,target,mask,edit,time,torch.tensor([.1]))
    assert p==0 and g==0


def test_preservation_ignores_object_and_known_pixels():
    bg=torch.zeros(1,3,8,8);mask=torch.zeros(1,8,8,dtype=torch.bool);mask[:,1:7,1:7]=True
    edit=torch.zeros_like(mask);edit[:,3:5,3:5]=True
    x=bg.clone();x[:,:,3:5,3:5]=1;x[:,:,0,:]=1
    ground,border=background_preservation(x,bg,mask,edit,torch.tensor([0]),torch.tensor([.5]))
    assert ground==0 and border==0
    x[:,:,1,1]=1;x.requires_grad_()
    ground,border=background_preservation(x,bg,mask,edit,torch.tensor([0]),torch.tensor([.5]))
    assert ground>0 and border>0
    (ground+border).backward();assert x.grad[:,:,1,1].abs().sum()>0
    a,b=background_preservation(x,bg,mask,edit,torch.tensor([0]),torch.tensor([.01]))
    assert a==0 and b==0


def test_noise_and_denoising_preserve_known_background():
    torch.set_num_threads(2);torch.manual_seed(4)
    model=DiffusionInserter(steps=4,width=8)
    bg=torch.rand(1,3,64,64)*2-1;target=torch.rand_like(bg)*2-1
    mask=torch.zeros((1,64,64),dtype=torch.bool);mask[:,42:62,20:44]=True
    noisy=model.corrupt(target,bg,mask,torch.tensor([3]),torch.randn_like(bg))
    assert torch.equal(noisy.masked_select(~mask[:,None]),bg.masked_select(~mask[:,None]))
    result=model.sample(bg,mask,torch.tensor([3]),seed=42)
    assert result.shape==bg.shape and torch.isfinite(result).all()
    assert torch.equal(result.masked_select(~mask[:,None]),bg.masked_select(~mask[:,None]))
    assert torch.all(model.alpha_bar[1:]<model.alpha_bar[:-1])
    assert torch.isfinite(model.posterior_variance).all()
    assert model.alpha_bar[-1]<.001
