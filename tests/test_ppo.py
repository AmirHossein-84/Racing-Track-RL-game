import torch
from racing.ppo import Policy, gae, optimize, save_checkpoint, load_policy
from racing.sim import OBS

def test_gae_terminal():
    r=torch.tensor([[1.],[2.]])
    a,ret=gae(r,torch.zeros_like(r),torch.ones_like(r),torch.tensor([100.]))
    assert torch.equal(a,r) and torch.equal(ret,r)

def test_update_and_checkpoint(tmp_path):
    torch.manual_seed(7)
    model=Policy(); opt=torch.optim.Adam(model.parameters(),lr=.001)
    obs=torch.randn(8,4,OBS)
    with torch.no_grad():
        dist,v=model(obs); action=dist.sample(); log=dist.log_prob(action).sum(-1)
    before=model.actor.weight.detach().clone()
    loss=optimize(model,opt,obs,action,log,torch.randn(8,4),torch.ones(8,4),epochs=2)
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before,model.actor.weight)
    save_checkpoint(model,opt,"oval","champion",32,1.,tmp_path)
    restored,data=load_policy("oval",root=tmp_path)
    assert data["steps"]==32
    torch.testing.assert_close(restored.actor.weight,model.actor.weight)
