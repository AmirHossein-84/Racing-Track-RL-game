"""Local browser racing studio. No external web dependencies."""
import argparse
import json
import math
import os
import secrets
import threading
import time
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
from racing.sim import MAPS, Track, World, DT
from racing.ppo import Trainer, checkpoint_path, load_policy

ROOT=Path("checkpoints_v3")
LEGACY=Path("checkpoints")
ASSETS=Path(__file__).with_name("webui")
RATES=(0.5,1,2,4,8,16,0)
def clean(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return clean(obj.item())
    if isinstance(obj,float) and not math.isfinite(obj): return None
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [clean(v) for v in obj]
    return obj

class Studio:
    def __init__(self,root=ROOT,legacy=LEGACY):
        self.lock=threading.RLock()
        self.root=Path(root); self.legacy=Path(legacy)
        self.track=Track("oval","grand")
        self.trainer=None; self.mode="idle"; self.race=None
        self.policy=None; self.keys=(0.,0.); self.key_time=0.
        self.closed=threading.Event()
        self.message="Configure a session to begin."
        self.devices=["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
        self.clock=threading.Thread(target=self._race_loop,daemon=True); self.clock.start()
    def busy(self): return self.trainer is not None and self.trainer.thread.is_alive()
    def sources(self):
        return [{"id":f"{label}:{key}:{kind}","label":f"{MAPS[key][0]} / {kind}"+(" (legacy weights)" if label=="legacy" else "")}
                for label,root in (("grand",self.root),("legacy",self.legacy)) for key in MAPS for kind in ("champion","latest") if checkpoint_path(key,kind,root).is_file()]
    def config(self):
        return {"maps":[{"id":key,"name":value[0],"length":round(Track(key,"grand").total)} for key,value in MAPS.items()],
                "devices":self.devices,"default_device":os.getenv("APEX_DEVICE","cpu"),"sources":self.sources()}
    def geometry(self):
        t=self.track
        return clean({"id":t.key,"name":t.name,"width":t.width,"length":t.total,"points":t.points,"tangents":t.tangent,"max_speed":t.max_speed,"lookahead":t.lookahead})
    def status(self):
        with self.lock:
            snap=self.trainer.snapshot.copy() if self.trainer else {}
            if self.mode=="race" and self.race is not None:
                snap={"status":"Race" if self.active.any() else "Race ended","world":self.race.snapshot(),"race_reason":self.reasons,"race_active":self.active}
            elif self.mode=="idle": snap={}
            snap["status"]=snap.get("status","Ready")
            if self.busy() and self.trainer.pause_event.is_set(): snap["status"]="Paused"
            return clean({"mode":self.mode,"busy":self.busy(),"map":self.track.key,"message":self.message,
                          "champion":checkpoint_path(self.track.key,root=self.root).exists(),"snapshot":snap,"time":time.monotonic()})
    def command(self,data):
        action=data.get("action")
        with self.lock:
            if action=="keys":
                self.keys=(max(-1.,min(1.,float(data.get("steer",0)))),max(-1.,min(1.,float(data.get("throttle",0)))))
                self.key_time=time.monotonic()
                return {}
            if action=="rate":
                rate=float(data["rate"])
                if rate not in RATES: raise ValueError("Invalid training rate")
                if self.busy(): self.trainer.rate=rate
                return {}
            if action in ("pause","resume","stop"):
                if not self.busy(): raise ValueError("No training session running")
                getattr(self.trainer,action)()
                self.message={"pause":"Pause requested","resume":"Training resumed","stop":"Saving at safe point"}[action]
                return {}
            if self.busy(): raise ValueError("Stop training before changing session")
            if action=="map":
                self.track=Track(data["map"],"grand"); self.mode="idle"; self.race=None; self.trainer=None
                return {"track":self.geometry()}
            if action=="reset":
                self.mode="idle"; self.race=None; self.trainer=None; self.message="Session reset. Checkpoints retained."
                return {}
            if action=="start":
                n=int(data.get("agents",64)); device=data.get("device","cpu")
                rate=float(data.get("rate",1)); lr=float(data.get("lr",.0003)); seed=int(data.get("seed",7))
                if not 8<=n<=256 or device not in self.devices or rate not in RATES or not .00001<=lr<=.003 or not 0<=seed<=2147483647: raise ValueError("Invalid training settings")
                source=data.get("source",""); source_root=self.root; src=None
                if source:
                    if source not in {s["id"] for s in self.sources()}: raise ValueError("Unknown checkpoint")
                    label,key,kind=source.split(":"); src=(key,kind); source_root=self.legacy if label=="legacy" else self.root
                self.race=None; self.mode="train"
                self.trainer=Trainer(self.track.key,n,device,seed,rate,src,root=self.root,lr=lr,spawn_mode=data.get("spawn","mixed"),layout="grand",source_root=source_root)
                self.trainer.start(); self.message="Real PPO training / shared policy"
                return {}
            if action in ("practice","race"):
                self.policy=load_policy(self.track.key,root=self.root)[0] if action=="race" else None
                self.race=World(self.track,2 if self.policy is not None else 1,seed=7,limit=self.track.race_limit,goal_laps=3)
                self.race.reset(randomize=False)
                self.active=np.ones(self.race.n,bool); self.reasons=["Driving"]*self.race.n
                self.keys=(0.,0.); self.key_time=0.; self.mode="race"; self.message="WASD / arrows • three laps • ghost opponents"
                return {}
            raise ValueError("Unknown action")
    def _race_loop(self):
        while not self.closed.wait(DT):
            with self.lock:
                if self.mode!="race" or self.race is None or not self.active.any(): continue
                try:
                    act=self.policy.act(self.race.observe()) if self.policy is not None else np.zeros((1,2),np.float32)
                    act[0]=self.keys if time.monotonic()-self.key_time<.5 else (0.,0.)
                    _,_,done,info=self.race.step(act,self.active)
                    self.active &= ~done
                    for i in np.flatnonzero(done): self.reasons[i]="Finished" if info["finish"][i] else "Crashed" if info["crash"][i] else "Time up"
                    if not self.active.any():
                        finish=[i for i,r in enumerate(self.reasons) if r=="Finished"]
                        if not finish: self.message="Race ended — no finishers"
                        elif len(finish)==2 and self.race.age[0]==self.race.age[1]: self.message="Race ended — draw"
                        else: self.message="Race ended — "+("PLAYER WINS" if min(finish,key=lambda i:self.race.age[i])==0 else "AI WINS")
                except Exception as exc:
                    self.active[:]=False; self.message=str(exc)
    def close(self):
        self.closed.set()
        if self.busy(): self.trainer.stop(); self.trainer.thread.join()
        self.clock.join()

def make_server(studio,port=0):
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send(self,status,data,mime):
            self.send_response(status); self.send_header("Content-Type",mime); self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store"); self.send_header("X-Content-Type-Options","nosniff"); self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError): pass
        def j(self,obj,status=200): self.send(status,json.dumps(clean(obj),allow_nan=False).encode(),"application/json")
        def valid_host(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}")
        def do_GET(self):
            if not self.valid_host(): self.j({"error":"Invalid host"},403); return
            if self.path=="/api/config": self.j({**studio.config(),"token":token,"track":studio.geometry()})
            elif self.path=="/api/state": self.j(studio.status())
            elif self.path in ("/","/style.css","/studio.js"):
                file={" /":"index.html","/":"index.html","/style.css":"style.css","/studio.js":"studio.js"}[self.path]
                mime={"index.html":"text/html; charset=utf-8","style.css":"text/css","studio.js":"text/javascript"}[file]
                self.send(200,(ASSETS/file).read_bytes(),mime)
            else: self.j({"error":"Not found"},404)
        def do_POST(self):
            if not self.valid_host(): self.j({"error":"Invalid host"},403); return
            if self.path!="/api/command": self.j({"error":"Not found"},404); return
            if self.headers.get("X-Apex-Token")!=token: self.j({"error":"Invalid token"},403); return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=8192: raise ValueError("Invalid request size")
                self.j(studio.command(json.loads(self.rfile.read(n))))
            except (ValueError,TypeError,KeyError,FileNotFoundError) as exc: self.j({"error":str(exc)},400)
            except Exception as exc: self.j({"error":str(exc)},500)
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=0); parser.add_argument("--no-browser",action="store_true"); parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args(); studio=Studio(); server=make_server(studio,args.port)
    url=f"http://127.0.0.1:{server.server_port}/"
    print("APEX / RL Studio  |  "+url+"  |  Ctrl+C to stop",flush=True)
    try:
        if args.smoke:
            from urllib.request import urlopen
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            for endpoint in ("","style.css","studio.js","api/config","api/state"):
                with urlopen(url+endpoint,timeout=10) as response: assert response.status==200 and response.read()
            server.shutdown(); thread.join()
        else:
            if not args.no_browser: threading.Timer(.5,lambda:webbrowser.open(url)).start()
            server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); studio.close()

if __name__=="__main__": main()
