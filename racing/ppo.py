"""Actual on-policy PPO with GAE, independent evaluation and local checkpoints."""
import time
import threading
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from racing.sim import World, Track, OBS, DT

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(OBS,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
        self.actor=nn.Linear(128,2)
        self.critic=nn.Linear(128,1)
        self.log_std=nn.Parameter(torch.full((2,),-.55))
        for layer in (self.body[0],self.body[2],self.actor,self.critic):
            nn.init.orthogonal_(layer.weight, .01 if layer is self.actor else 1.0)
            nn.init.zeros_(layer.bias)
    def forward(self,x):
        h=self.body(x)
        return Normal(self.actor(h),self.log_std.clamp(-3,1).exp()),self.critic(h).squeeze(-1)
    @torch.no_grad()
    def act(self,obs):
        x=torch.as_tensor(obs,dtype=torch.float32,device=next(self.parameters()).device)
        return self(x)[0].mean.clamp(-1,1).cpu().numpy()

def gae(rewards,values,dones,last,gamma=.99,lam=.95):
    adv=torch.zeros_like(rewards)
    a=torch.zeros_like(last)
    for i in reversed(range(len(rewards))):
        nxt=last if i==len(rewards)-1 else values[i+1]
        mask=1-dones[i]
        a=rewards[i]+gamma*nxt*mask-values[i]+gamma*lam*mask*a
        adv[i]=a
    return adv,adv+values

def optimize(model,opt,obs,actions,oldlog,adv,returns,epochs=4):
    x=obs.flatten(0,1); act=actions.flatten(0,1); old=oldlog.flatten()
    a=adv.flatten(); a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
    target=returns.flatten(); stats=[]
    for _ in range(epochs):
        for ix in torch.randperm(len(x),device=x.device).split(512):
            dist,v=model(x[ix])
            ratio=(dist.log_prob(act[ix]).sum(-1)-old[ix]).exp()
            loss=-torch.minimum(ratio*a[ix],ratio.clamp(.8,1.2)*a[ix]).mean()
            loss=loss+.5*(v-target[ix]).square().mean()-.008*dist.entropy().sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
            stats.append(float(loss.detach()))
    return float(np.mean(stats))

def checkpoint_path(map_key,kind="champion",root="checkpoints"):
    return Path(root)/map_key/(kind+".pt")

def load_policy(map_key,kind="champion",device="cpu",root="checkpoints"):
    p=checkpoint_path(map_key,kind,root)
    data=torch.load(p,map_location=device,weights_only=True)
    if data["version"]!=1: raise ValueError("Unsupported checkpoint version")
    model=Policy().to(device); model.load_state_dict(data["model"])
    return model,data

def save_checkpoint(model,optimizer,map_key,kind,steps,score,root="checkpoints"):
    p=checkpoint_path(map_key,kind,root); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    torch.save({"version":1,"map":map_key,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                "steps":steps,"score":score},tmp)
    tmp.replace(p)

@torch.no_grad()
def evaluate(model,track,seed=1009,limit=900,stop=None,pause=None,on_pause=None,goal_laps=1):
    world=World(track,4,seed,limit=limit,goal_laps=goal_laps)
    active=np.ones(4,bool)
    for _ in range(limit):
        while pause is not None and pause.is_set():
            if on_pause is not None: on_pause()
            if stop is not None and stop.wait(.04): return None
            if stop is None: time.sleep(.04)
        if stop is not None and stop.is_set(): return None
        _,_,done,_=world.step(model.act(world.observe()),active)
        active &= ~done
        if not active.any(): break
    laps=world.progress/(track.total*goal_laps)
    completed=laps>=1
    # Rank by finish rate, then forward distance, then time for finishers.
    return float(10*completed.mean()+np.clip(laps,0,1).mean()-.0001*np.where(completed,world.age,limit).mean())

class Trainer:
    def __init__(self,map_key,n=64,device="cpu",seed=7,rate=8,source=None,root="checkpoints",lr=3e-4,horizon=128,max_updates=None,spawn_mode="grid",layout="legacy",source_root=None):
        self.map_key,self.n,self.device,self.seed=map_key,n,device,seed
        self.rate,self.source,self.root,self.lr,self.horizon=rate,source,root,lr,horizon
        self.max_updates=max_updates
        self.layout=layout; self.source_root=source_root or root
        if spawn_mode not in ("grid","mixed"): raise ValueError("Invalid spawn mode")
        self.spawn_mode=spawn_mode
        self.stop_event=threading.Event(); self.pause_event=threading.Event()
        self.snapshot={"status":"Starting","steps":0,"episodes":0,"updates":0,"reward":0.,"best":0.,"score":None,"history":[],"world":None,"sps":0.}
        self.thread=threading.Thread(target=self.run,daemon=True)
    def start(self): self.thread.start()
    def stop(self): self.stop_event.set()
    def pause(self): self.pause_event.set()
    def resume(self): self.pause_event.clear()
    def publish(self,**kwargs): self.snapshot={**self.snapshot,**kwargs}
    def run(self):
        try: self.train()
        except Exception as exc: self.publish(status="Error",error=str(exc))
    def train(self):
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        track=Track(self.map_key,self.layout); world=World(track,self.n,self.seed,limit=track.training_limit)
        model=Policy().to(self.device); opt=torch.optim.Adam(model.parameters(),lr=self.lr)
        initial_steps=0
        if self.source:
            source,kind=self.source
            loaded,data=load_policy(source,kind,self.device,self.source_root)
            model.load_state_dict(loaded.state_dict())
            if source==self.map_key and kind=="latest" and self.source_root==self.root:
                initial_steps=int(data["steps"])
                opt.load_state_dict(data["optimizer"])
                for group in opt.param_groups: group["lr"]=self.lr
        steps=initial_steps; episodes=0; updates=0; best=0.; hist=deque(maxlen=150); recent=deque(maxlen=100)
        best_score=-float("inf")
        if checkpoint_path(self.map_key,root=self.root).exists():
            _,data=load_policy(self.map_key,device=self.device,root=self.root)
            best_score=float(data["score"])
        obs=world.observe()
        self.publish(status="Training",world=world.snapshot(),score=None if not np.isfinite(best_score) else best_score)
        while not self.stop_event.is_set() and (self.max_updates is None or updates<self.max_updates):
            batches=[[] for _ in range(6)]; start=time.perf_counter(); paused=0.
            for _ in range(self.horizon):
                while self.pause_event.is_set() and not self.stop_event.is_set():
                    self.publish(status="Paused"); t=time.perf_counter(); self.stop_event.wait(.04); paused+=time.perf_counter()-t
                if self.stop_event.is_set(): break
                tick=time.perf_counter()
                with torch.no_grad():
                    x=torch.as_tensor(obs,device=self.device)
                    dist,v=model(x); action=dist.sample(); log=dist.log_prob(action).sum(-1)
                _,r,done,_=world.step(action.cpu().numpy())
                best=max(best,float(world.progress.max()/track.total))
                for i in np.flatnonzero(done): recent.append(float(world.returns[i])); episodes+=1
                ids=np.flatnonzero(done)
                if self.spawn_mode=="mixed" and len(ids):
                    spread=world.rng.random(len(ids))<.5
                    world.reset(ids[~spread]); world.reset(ids[spread],spread=True)
                else: world.reset(ids)
                for seq,item in zip(batches,(x,action,log,v,torch.as_tensor(r,device=self.device),torch.as_tensor(done.astype(np.float32),device=self.device))): seq.append(item)
                obs=world.observe(); steps+=self.n
                self.publish(status="Training",steps=steps,episodes=episodes,best=best,world=world.snapshot())
                if self.rate>0: self.stop_event.wait(max(0,DT/self.rate-(time.perf_counter()-tick)))
            if not batches[0]: break
            if len(batches[0])<self.horizon: break
            x,act,log,vals,rew,done=map(torch.stack,batches)
            self.publish(status="Updating PPO")
            with torch.no_grad():
                _,last=model(torch.as_tensor(obs,device=self.device))
                adv,ret=gae(rew,vals,done,last)
            loss=optimize(model,opt,x,act,log,adv,ret)
            updates+=1
            mean=float(np.mean(recent)) if recent else 0.
            hist.append(mean)
            self.publish(updates=updates,reward=mean,history=list(hist),loss=loss,sps=self.horizon*self.n/max(.001,time.perf_counter()-start-paused))
            if updates==1 or updates%5==0 or updates==self.max_updates:
                self.publish(status="Evaluating")
                score=evaluate(model,track,limit=900 if self.layout=="legacy" else 2600,stop=self.stop_event,pause=self.pause_event,on_pause=lambda:self.publish(status="Paused"))
                if score is not None and score>best_score:
                    best_score=score; save_checkpoint(model,opt,self.map_key,"champion",steps,score,self.root)
                    self.publish(score=score)
                save_checkpoint(model,opt,self.map_key,"latest",steps,best_score,self.root)
        save_checkpoint(model,opt,self.map_key,"latest",steps,best_score,self.root)
        self.publish(status="Stopped")
