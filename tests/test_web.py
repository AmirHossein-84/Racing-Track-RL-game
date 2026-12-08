import json
import threading
import time
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import pytest
import numpy as np
from racing.sim import MAPS,Track,World
from racing.web import Studio,make_server

@pytest.mark.parametrize("key",MAPS)
def test_grand_layout(key):
    a=Track(key); b=Track(key,"grand")
    assert b.total/a.total==pytest.approx(2.65,rel=.001)
    assert b.max_speed<a.max_speed
    w=World(b,8,limit=b.training_limit)
    for _ in range(10): obs,r,done,_=w.step(np.zeros((8,2)))
    assert np.isfinite(obs).all() and not done.any()

def test_browser_api(tmp_path):
    studio=Studio(tmp_path/"new",tmp_path/"old")
    server=make_server(studio); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    base="http://127.0.0.1:%d"%server.server_port
    def get(path):
        with urlopen(base+path,timeout=10) as r: return json.load(r)
    def post(action,**data):
        req=Request(base+"/api/command",data=json.dumps(dict(action=action,**data)).encode(),headers={"Content-Type":"application/json","X-Apex-Token":token})
        with urlopen(req,timeout=10) as r: return json.load(r)
    def wait(fn):
        end=time.monotonic()+30
        while time.monotonic()<end:
            s=get("/api/state")
            assert s["snapshot"]["status"]!="Error",s
            if fn(s): return s
            time.sleep(.04)
        pytest.fail("State timeout")
    try:
        c=get("/api/config"); token=c["token"]; assert len(c["maps"])==4
        with urlopen(base+"/",timeout=10) as r: assert b"Race intelligence" in r.read()
        with pytest.raises(HTTPError) as err:
            urlopen(Request(base+"/api/command",data=b"{}"))
        assert err.value.code==403
        assert post("map",map="apex")["track"]["id"]=="apex"
        post("practice"); post("keys",steer=0,throttle=1)
        wait(lambda s:s["snapshot"].get("world",{}).get("speed",[0])[0]>0)
        post("reset"); post("start",agents=8,rate=0,device="cpu")
        wait(lambda s:s["snapshot"].get("steps",0)>=1024)
        post("pause"); wait(lambda s:s["snapshot"]["status"]=="Paused")
        post("resume"); post("stop"); wait(lambda s:not s["busy"])
        assert (tmp_path/"new"/"apex"/"latest.pt").exists()
    finally:
        server.shutdown(); thread.join(); server.server_close(); studio.close()
