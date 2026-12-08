"""Vectorized, deterministic top-down racing simulation. No display dependency."""
from dataclasses import dataclass
import numpy as np

DT = 0.05
MAX_SPEED = 270.0
OBS = 12
MAPS = {
    "oval": ("Neon Oval", 47, [(240,325),(320,150),(650,150),(800,325),(650,500),(320,500)]),
    "coastal": ("Coastal Sprint", 40, [(205,310),(270,135),(500,115),(775,165),(805,345),(650,490),(490,400),(335,510),(185,465)]),
    "apex": ("Apex Circuit", 36, [(170,280),(230,125),(425,125),(500,270),(625,145),(805,180),(805,420),(650,505),(470,490),(355,365),(205,490)]),
    "switchback": ("Switchback GP", 33, [(185,300),(210,125),(455,110),(465,290),(620,325),(650,120),(805,150),(820,475),(625,525),(480,445),(325,540),(175,475)]),
}

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

@dataclass
class Track:
    key: str
    layout: str = "legacy"
    def __post_init__(self):
        self.name, self.width, controls = MAPS[self.key]
        if self.layout not in ("legacy","grand"): raise ValueError("Unknown layout")
        self.max_speed=MAX_SPEED if self.layout=="legacy" else 190.
        self.acceleration=185. if self.layout=="legacy" else 105.
        self.lookahead=(25,65,125,200) if self.layout=="legacy" else (35,90,170,290)
        self.training_limit=1000 if self.layout=="legacy" else 6000
        self.race_limit=2400 if self.layout=="legacy" else 8000
        if self.layout=="grand":
            # 2.65x longer centerline; road width stays proportionate to car dimensions.
            self.width *= 1.30
        p = np.asarray(controls, dtype=np.float32)
        if self.layout=="grand": p=(p-np.array([100,80],np.float32))*2.65+180
        samples = []
        for i in range(len(p)):
            a,b,c,d = [p[(i+j)%len(p)] for j in (-1,0,1,2)]
            t = np.linspace(0,1,24,endpoint=False,dtype=np.float32)[:,None]
            samples.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
        self.points = np.concatenate(samples)
        self.vec = np.roll(self.points,-1,axis=0)-self.points
        self.lengths = np.linalg.norm(self.vec,axis=1)
        self.tangent = self.vec/self.lengths[:,None]
        self.arc = np.concatenate(([0.],np.cumsum(self.lengths,dtype=np.float64)))
        self.total = float(self.arc[-1])
    def at(self, s):
        s = np.asarray(s) % self.total
        i = np.searchsorted(self.arc,s,side="right")-1
        return self.points[i]+self.tangent[i]*(s-self.arc[i])[...,None], self.tangent[i]
    def project(self, pos):
        diff = pos[:,None,:]-self.points[None,:,:]
        t = np.clip(np.sum(diff*self.tangent[None,:,:],axis=2),0,self.lengths)
        residual = diff-t[:,:,None]*self.tangent
        j = np.argmin(np.sum(residual**2,axis=2),axis=1)
        r = np.arange(len(pos))
        delta = residual[r,j]
        tang = self.tangent[j]
        lateral = tang[:,0]*delta[:,1]-tang[:,1]*delta[:,0]
        return self.arc[j]+t[r,j], lateral, np.linalg.norm(delta,axis=1), tang

class World:
    """Independent ghost cars share one track, but never collide with each other."""
    def __init__(self, track, n=64, seed=7, limit=1000, goal_laps=3):
        if not 1 <= n <= 512: raise ValueError("car count must be 1..512")
        self.track, self.n, self.limit, self.goal_laps = track,n,limit,goal_laps
        self.rng = np.random.default_rng(seed)
        self.pos=np.zeros((n,2),np.float32)
        self.heading=np.zeros(n,np.float32)
        self.speed=np.zeros(n,np.float32)
        self.arc=np.zeros(n)
        self.progress=np.zeros(n)
        self.age=np.zeros(n,np.int32)
        self.returns=np.zeros(n,np.float32)
        self.reset()
    def reset(self, ids=None, randomize=True, spread=False):
        ids=np.arange(self.n) if ids is None else np.asarray(ids,dtype=int)
        if not len(ids): return
        s=self.rng.uniform(0,self.track.total,len(ids)) if spread else np.zeros(len(ids))
        pos,tan=self.track.at(s)
        offset=self.rng.uniform(-self.track.width*.23,self.track.width*.23,len(ids)) if randomize else np.zeros(len(ids))
        self.pos[ids]=pos+np.stack((-tan[:,1],tan[:,0]),1)*offset[:,None]
        self.heading[ids]=np.arctan2(tan[:,1],tan[:,0])
        self.speed[ids]=0
        self.arc[ids]=self.track.project(self.pos[ids])[0]
        self.progress[ids]=0; self.age[ids]=0; self.returns[ids]=0
    def observe(self):
        arc, lat, _, tan=self.track.project(self.pos)
        angle=wrap(np.arctan2(tan[:,1],tan[:,0])-self.heading)
        c,s=np.cos(self.heading),np.sin(self.heading)
        vals=[self.speed/self.track.max_speed,lat/self.track.width,np.sin(angle),np.cos(angle)]
        for ahead in self.track.lookahead:
            target,_=self.track.at(arc+ahead)
            d=(target-self.pos)/ahead
            vals.extend([d[:,0]*c+d[:,1]*s,-d[:,0]*s+d[:,1]*c])
        return np.stack(vals,axis=1).astype(np.float32)
    def step(self, action, active=None):
        action=np.clip(np.asarray(action,dtype=np.float32),-1,1)
        if action.shape!=(self.n,2): raise ValueError("expected (n,2) actions")
        active=np.ones(self.n,bool) if active is None else np.asarray(active,bool)
        steer, throttle=action.T
        v=np.clip(self.speed+DT*(self.track.acceleration*np.maximum(throttle,0)+260*np.minimum(throttle,0)-.24*self.speed),0,self.track.max_speed)
        h=wrap(self.heading+DT*2.7*steer*(.25+.75*v/self.track.max_speed))
        pos=self.pos+DT*v[:,None]*np.stack((np.cos(h),np.sin(h)),1)
        arc,lat,dist,tan=self.track.project(pos)
        delta=(arc-self.arc+self.track.total/2)%self.track.total-self.track.total/2
        delta=np.clip(delta,-self.track.max_speed*DT*1.5,self.track.max_speed*DT*1.5)
        self.pos[active]=pos[active]; self.heading[active]=h[active]; self.speed[active]=v[active]
        self.arc[active]=arc[active]; self.progress[active]+=delta[active]; self.age[active]+=1
        crash=(dist>self.track.width-9)&active
        finish=(self.progress>=self.track.total*self.goal_laps)&active
        timeout=(self.age>=self.limit)&active
        done=crash|finish|timeout
        reward=(delta/10-.025-.045*(lat/self.track.width)**2-4*crash+8*finish).astype(np.float32)
        reward[~active]=0; self.returns+=reward
        return self.observe(),reward,done,{"crash":crash,"finish":finish,"timeout":timeout}
    def snapshot(self):
        return {"pos":self.pos.copy(),"heading":self.heading.copy(),"speed":self.speed.copy(),
                "progress":self.progress.copy(),"age":self.age.copy()}
