"""Interactive desktop studio. Run with python -m racing.app."""
import argparse
import os
import math
import numpy as np
import pygame as pg
import torch
from racing.sim import MAPS, Track, World, DT
from racing.ppo import Trainer, checkpoint_path, load_policy

BG=(11,16,25); PANEL=(20,29,43); MUTE=(148,167,184); WHITE=(232,240,246)
MINT=(67,224,184); BLUE=(102,145,244); ORANGE=(255,175,95)
W,H=1320,840

def xy(p):
    return tuple(int(round(float(v))) for v in p)

def polygon(surface,color,points):
    pg.draw.polygon(surface,color,[xy(p) for p in points])

def line(surface,color,a,b,width=1):
    pg.draw.line(surface,color,xy(a),xy(b),width)

class Studio:
    def __init__(self):
        pg.init()
        self.screen=pg.display.set_mode((W,H),pg.RESIZABLE)
        pg.display.set_caption("APEX / RL - Racing Intelligence Studio")
        self.canvas=pg.Surface((W,H)); self.clock=pg.time.Clock()
        self.fonts={n:pg.font.SysFont("segoeui",n) for n in (12,14,16,18,22,28,34)}
        self.map_key="oval"; self.track=Track(self.map_key); self.n=64
        self.rates=[1,4,8,16,0]; self.rate_i=2
        self.devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
        self.device=os.environ.get('APEX_DEVICE','cpu')
        if self.device not in self.devices: self.device='cpu'
        self.trainer=None; self.mode="idle"
        self.sources=[None]; self.source_i=0; self.race=None; self.policy=None
        self.buttons=[]; self.message="Select a circuit and start a new experiment."
        self.show_guides=True; self.lr=3e-4; self.acc=0.; self.seed=7; self.spawn_mode="grid"; self.refreshed_trainer=None; self.race_active=None; self.race_finished=None; self.race_reason=None; self.lrs=[1e-4,3e-4,1e-3]; self.lr_i=1
        self.refresh_sources(); self.build_track()
    def refresh_sources(self):
        old=self.sources[self.source_i] if self.sources else None
        self.sources=[None]+[(k,kind) for k in MAPS for kind in ("champion","latest") if checkpoint_path(k,kind).exists()]
        self.source_i=self.sources.index(old) if old in self.sources else 0
    def busy(self): return self.trainer is not None and self.trainer.thread.is_alive()
    def build_track(self):
        self.track_surface=pg.Surface((940,630))
        s=self.track_surface; s.fill((18,35,38))
        for x in range(0,940,25): line(s,(23,43,45),(x,0),(x,630))
        for y in range(0,630,25): line(s,(23,43,45),(0,y),(940,y))
        p=self.track.points; t=self.track.tangent
        normal=np.stack((-t[:,1],t[:,0]),1); width=self.track.width
        outer=p+normal*(width+6); inner=p-normal*(width+6)
        for i in range(len(p)):
            j=(i+1)%len(p)
            polygon(s,(43,65,58),[outer[i],outer[j],inner[j],inner[i]])
            a,b,c,d=p[i]+normal[i]*width,p[j]+normal[j]*width,p[j]-normal[j]*width,p[i]-normal[i]*width
            polygon(s,(49,57,68),[a,b,c,d])
            color=(232,235,235) if (i//3)%2 else (209,80,80)
            line(s,color,a,b,4); line(s,color,c,d,4)
            if i%6<3: line(s,(103,115,126),p[i],p[j],1)
        p0,t0=self.track.at(0); n0=np.array([-t0[1],t0[0]])
        for i in range(10):
            for j in range(2):
                a=p0+n0*((i/10*2-1)*width)+t0*j*6
                b=a+n0*(width/5)
                polygon(s,(225,230,234) if (i+j)%2==0 else (18,23,30),[a,b,b+t0*6,a+t0*6])
    def text(self,t,x,y,size=16,color=WHITE):
        self.canvas.blit(self.fonts[size].render(str(t),True,color),(x,y))
    def rect(self,x,y,w,h,color=PANEL,r=10):
        pg.draw.rect(self.canvas,color,(x,y,w,h),border_radius=r)
    def button(self,label,x,y,w,h,fn,enabled=True,primary=False):
        rect=pg.Rect(x,y,w,h); self.buttons.append((rect,fn,enabled))
        c=MINT if primary and enabled else (30,44,61) if enabled else (24,31,42)
        self.rect(x,y,w,h,c,7)
        f=self.fonts[14].render(label,True,BG if primary and enabled else WHITE if enabled else (85,99,113))
        self.canvas.blit(f,f.get_rect(center=rect.center))
    def change_map(self):
        if self.busy(): return
        keys=list(MAPS); self.map_key=keys[(keys.index(self.map_key)+1)%len(keys)]
        self.track=Track(self.map_key); self.build_track(); self.race=None; self.mode="idle"; self.trainer=None
        self.spawn_mode="mixed" if self.map_key in ("coastal","apex") else "grid"
    def start(self):
        if self.busy(): return
        self.refresh_sources()
        self.race=None; self.mode="train"
        self.refreshed_trainer=None
        self.trainer=Trainer(self.map_key,self.n,self.device,self.seed,self.rates[self.rate_i],self.sources[self.source_i],lr=self.lr,spawn_mode=self.spawn_mode)
        self.trainer.start(); self.message="Training: shared policy, independent ghost cars."
    def pause(self):
        if not self.busy(): return
        if self.trainer.pause_event.is_set(): self.trainer.resume()
        else: self.trainer.pause()
    def stop(self):
        if self.busy(): self.trainer.stop(); self.message="Stopping at the next safe point..."
    def start_race(self,practice=False):
        if self.busy(): return
        self.policy=None
        if not practice:
            try: self.policy,_=load_policy(self.map_key)
            except Exception:
                self.message="Train a champion first, or select Practice."; return
        self.race=World(self.track,1 if practice else 2,self.seed,limit=2400,goal_laps=3)
        self.race.reset(randomize=False)
        self.race_active=np.ones(self.race.n,bool); self.race_finished=np.zeros(self.race.n,bool)
        self.race_reason=["Driving"]*self.race.n
        self.mode="race"; self.acc=0.; self.message="WASD / arrows to drive. Three laps. R = restart."
    def tick_race(self,dt):
        if self.mode!="race" or self.race is None: return
        self.acc=min(self.acc+dt,.25)
        while self.acc>=DT and self.race_active.any():
            self.acc-=DT; keys=pg.key.get_pressed()
            steer=int(keys[pg.K_RIGHT] or keys[pg.K_d])-int(keys[pg.K_LEFT] or keys[pg.K_a])
            throttle=int(keys[pg.K_UP] or keys[pg.K_w])-int(keys[pg.K_DOWN] or keys[pg.K_s])
            act=self.policy.act(self.race.observe()) if self.policy is not None else np.zeros((1,2),np.float32)
            act[0]=[steer,throttle]
            _,_,done,info=self.race.step(act,self.race_active)
            self.race_finished |= info["finish"]; self.race_active &= ~done
            for i in np.flatnonzero(done):
                self.race_reason[i]="Finished" if info["finish"][i] else "Crashed" if info["crash"][i] else "Time up"
            if not self.race_active.any():
                finish=np.flatnonzero(self.race_finished)
                if len(finish):
                    ages=self.race.age[finish]
                    winner=finish[np.argmin(ages)]
                    tie=len(finish)>1 and ages[0]==ages[1]
                    self.message="Race complete: "+("DRAW" if tie else "PLAYER WINS" if winner==0 else "AI WINS")
                else: self.message="Race ended without a finisher."
    def car(self,pos,h,color,scale=1.):
        x,y=pos+np.array([16,112]); c,s=math.cos(h),math.sin(h)
        def poly(coords): return [(x+scale*(a*c-b*s),y+scale*(a*s+b*c)) for a,b in coords]
        pg.draw.polygon(self.canvas,(9,13,20),poly([(-13,-7),(12,-7),(15,0),(12,7),(-13,7)]))
        pg.draw.polygon(self.canvas,color,poly([(-11,-5),(9,-5),(13,0),(9,5),(-11,5)]))
        pg.draw.polygon(self.canvas,(20,32,45),poly([(-4,-4),(3,-4),(4,4),(-4,4)]))
        pg.draw.line(self.canvas,WHITE,*poly([(9,-4),(9,4)]),1)
    def change_spawn(self):
        self.spawn_mode="mixed" if self.spawn_mode=="grid" else "grid"
    def reset_session(self):
        if self.busy(): return
        self.mode="idle"; self.race=None; self.policy=None; self.trainer=None
        self.source_i=0; self.message="Session reset. Saved champions were kept."
    def change_rate(self):
        self.rate_i=(self.rate_i+1)%len(self.rates)
        if self.busy(): self.trainer.rate=self.rates[self.rate_i]
    def change_lr(self):
        self.lr_i=(self.lr_i+1)%len(self.lrs); self.lr=self.lrs[self.lr_i]
    def draw(self):
        self.canvas.fill(BG); self.buttons=[]
        snap=self.trainer.snapshot if self.trainer else {}
        self.text("APEX / RL",20,15,34,MINT); self.text("RACING INTELLIGENCE STUDIO",22,59,12,MUTE)
        self.text("LIVE  /  PPO",1070,22,22,MINT); self.text("Race" if self.mode=="race" else snap.get("status","Ready"),1070,52,16)
        self.button("RESET SESSION",900,42,150,30,self.reset_session,not self.busy())
        self.button("SPAWN: "+self.spawn_mode.upper(),738,42,152,30,self.change_spawn,not self.busy())
        self.canvas.blit(self.track_surface,(16,112))
        self.text(self.track.name.upper(),32,122,18,WHITE)
        state=snap.get("world") if self.mode=="train" else self.race.snapshot() if self.mode=="race" else None
        if state is not None:
            lead=int(np.argmax(state["progress"]))
            for i,(p,h) in enumerate(zip(state["pos"],state["heading"])):
                if i!=lead: self.car(p,h,ORANGE if self.mode=="race" and i==0 else BLUE,.8)
            self.car(state["pos"][lead],state["heading"][lead],ORANGE if self.mode=="race" and lead==0 else MINT)
            if self.show_guides:
                p=state["pos"][lead]; arc=self.track.project(p[None,:])[0][0]
                for a in (25,65,125,200):
                    target,_=self.track.at(arc+a)
                    line(self.canvas,(67,160,142),p+[16,112],target+[16,112],1)
            if self.mode=="race":
                for i in range(self.race.n):
                    self.text(("%s  %.2f / 3 laps   %s   %.1fs" % ("PLAYER" if i==0 else "AI",max(0,state["progress"][i]/self.track.total),self.race_reason[i],state["age"][i]*DT)),32,665+i*28,18,ORANGE if i==0 else MINT)
        self.rect(972,92,332,650)
        self.text("EXPERIMENT",990,108,22)
        enabled=not self.busy()
        self.text("Circuit",990,145,14,MUTE)
        self.button(self.track.name+"  >",990,166,296,34,self.change_map,enabled)
        self.text("Parallel agents",990,212,14,MUTE)
        self.button("-",990,233,54,34,lambda:setattr(self,"n",max(8,self.n//2)),enabled)
        self.text(self.n,1115,237,22)
        self.button("+",1232,233,54,34,lambda:setattr(self,"n",min(256,self.n*2)),enabled)
        self.text("Compute / simulation speed",990,279,14,MUTE)
        self.button(self.device.upper(),990,300,142,34,lambda:setattr(self,"device",self.devices[(self.devices.index(self.device)+1)%len(self.devices)]),enabled)
        rate=self.rates[self.rate_i]
        self.button("MAX" if not rate else str(rate)+"x",1144,300,142,34,self.change_rate)
        self.text("Initialize from / transfer learning",990,347,14,MUTE)
        src=self.sources[self.source_i]
        self.button("Fresh policy" if src is None else src[0]+" / "+src[1],990,368,296,34,lambda:setattr(self,"source_i",(self.source_i+1)%len(self.sources)),enabled)
        self.button("START TRAINING",990,416,296,42,self.start,enabled,True)
        self.button("RESUME" if self.busy() and self.trainer.pause_event.is_set() else "PAUSE",990,468,142,36,self.pause,not enabled)
        self.button("STOP / SAVE",1144,468,142,36,self.stop,not enabled)
        self.button("RACE CHAMPION",990,515,142,36,self.start_race,enabled)
        self.button("PRACTICE",1144,515,142,36,lambda:self.start_race(True),enabled)
        self.button("GUIDES: "+("ON" if self.show_guides else "OFF"),990,561,142,32,lambda:setattr(self,"show_guides",not self.show_guides))
        self.button("LR: "+str(self.lr),1144,561,142,32,self.change_lr,enabled)
        self.text("MEAN EPISODE REWARD",990,608,12,MUTE)
        hist=snap.get("history",[])
        pg.draw.rect(self.canvas,(11,18,29),(990,630,296,80),border_radius=6)
        if len(hist)>1:
            lo,hi=min(hist),max(hist); span=max(hi-lo,1e-6)
            points=[(995+286*i/(len(hist)-1),705-70*(v-lo)/span) for i,v in enumerate(hist)]
            pg.draw.lines(self.canvas,MINT,False,points,2)
        metrics=[("STEPS",f'{snap.get("steps",0):,}'),("EPISODES",snap.get("episodes",0)),("UPDATES",snap.get("updates",0)),("BEST LAPS",f'{snap.get("best",0):.2f}'),("STEPS/S",f'{snap.get("sps",0):.0f}')]
        for i,(label,value) in enumerate(metrics):
            x=16+i*188; self.rect(x,754,178,65); self.text(label,x+12,762,12,MUTE); self.text(value,x+12,782,22)
        msg=snap.get("error",self.message)
        self.text(msg[:47],974,751,12,MUTE)
        if len(msg)>47: self.text(msg[47:94],974,766,12,MUTE)
        score=snap.get("score")
        self.text("Champion score: "+("--" if score is None else f"{score:.3f}"),974,784,16,MINT)
        self.text("Independent evaluation / 4 cars",974,805,12,MUTE)
        self.screen.blit(pg.transform.smoothscale(self.canvas,self.screen.get_size()),(0,0)); pg.display.flip()
    def run(self,frames=0,screenshot=None):
        running=True; count=0
        try:
            while running:
                dt=self.clock.tick(60)/1000
                for event in pg.event.get():
                    if event.type==pg.QUIT: running=False
                    elif event.type==pg.KEYDOWN and event.key==pg.K_r and self.mode=="race":
                        self.start_race(self.policy is None)
                    elif event.type==pg.MOUSEBUTTONDOWN and event.button==1:
                        sw,sh=self.screen.get_size()
                        pos=(event.pos[0]*W/sw,event.pos[1]*H/sh)
                        for rect,fn,enabled in self.buttons:
                            if enabled and rect.collidepoint(pos): fn(); break
                if self.trainer and not self.busy() and self.mode=="train" and self.refreshed_trainer is not self.trainer:
                    self.refresh_sources()
                    self.refreshed_trainer=self.trainer
                self.tick_race(dt); self.draw()
                count+=1
                if frames and count>=frames: running=False
            if screenshot: pg.image.save(self.canvas,screenshot)
        finally:
            if self.busy():
                self.trainer.stop(); self.trainer.thread.join()
            pg.quit()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--frames",type=int,default=0)
    parser.add_argument("--screenshot")
    args=parser.parse_args()
    Studio().run(args.frames,args.screenshot)

if __name__=="__main__": main()
