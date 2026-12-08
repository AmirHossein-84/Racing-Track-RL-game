import time
import numpy as np
import pytest
import torch
from racing.sim import MAPS
from racing.ppo import Trainer, checkpoint_path, load_policy

def wait_for(predicate, trainer, timeout=30):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        assert trainer.snapshot["status"]!="Error", trainer.snapshot
        if predicate(): return
        time.sleep(.02)
    pytest.fail("Timed out: "+str(trainer.snapshot["status"]))

def test_live_training_and_resume(tmp_path):
    t=Trainer("oval",n=8,rate=0,horizon=16,root=tmp_path)
    t.start()
    try:
        wait_for(lambda:t.snapshot["updates"]>=1 and checkpoint_path("oval",root=tmp_path).exists(),t)
        assert t.snapshot["world"]["pos"].shape==(8,2)
        assert np.isfinite(t.snapshot["reward"])
        t.pause()
        wait_for(lambda:t.snapshot["status"]=="Paused",t)
        steps=t.snapshot["steps"]
        time.sleep(.12)
        assert t.snapshot["steps"]==steps
        t.resume()
        wait_for(lambda:t.snapshot["steps"]>steps,t)
    finally:
        t.stop(); t.thread.join(30)
    assert not t.thread.is_alive()
    assert t.snapshot["status"]=="Stopped"
    _,data=load_policy("oval","latest",root=tmp_path)
    assert data["steps"]>=steps
    resume=Trainer("oval",n=8,rate=0,horizon=16,root=tmp_path,source=("oval","latest"))
    resume.start()
    try: wait_for(lambda:resume.snapshot["steps"]>data["steps"],resume)
    finally: resume.stop(); resume.thread.join(30)
    assert resume.snapshot["status"]=="Stopped"

def test_desktop_all_maps_and_race(monkeypatch,tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER","dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER","dummy")
    monkeypatch.chdir(tmp_path)
    import pygame as pg
    from racing.app import Studio
    from racing.ppo import Policy,save_checkpoint
    studio=Studio()
    try:
        for key in MAPS:
            assert studio.map_key==key
            studio.draw()
            studio.start_race(True)
            studio.tick_race(.1); studio.draw()
            assert studio.race.n==1
            studio.change_map()
        model=Policy(); opt=torch.optim.Adam(model.parameters())
        save_checkpoint(model,opt,"oval","champion",1,0.)
        studio.start_race()
        studio.tick_race(.15); studio.draw()
        assert studio.race.n==2
        studio.change_map()
        studio.n=8; studio.device="cpu"; studio.rate_i=4
        studio.start()
        wait_for(lambda:studio.trainer.snapshot["world"] is not None,studio.trainer)
        studio.draw()
        studio.stop(); studio.trainer.thread.join(30)
        assert studio.trainer.snapshot["status"]=="Stopped"
    finally:
        if studio.busy(): studio.stop(); studio.trainer.thread.join(30)
        pg.quit()

def test_transfer_to_other_map(tmp_path):
    source=Trainer("oval",n=8,rate=0,horizon=16,root=tmp_path,max_updates=1)
    source.start(); source.thread.join(30)
    assert source.snapshot["status"]=="Stopped"
    source_path=checkpoint_path("oval",root=tmp_path)
    original=source_path.read_bytes()
    target=Trainer("coastal",n=8,rate=0,horizon=16,root=tmp_path,source=("oval","champion"),max_updates=1)
    target.start(); target.thread.join(30)
    assert target.snapshot["status"]=="Stopped"
    assert target.snapshot["steps"]==128
    assert checkpoint_path("coastal",root=tmp_path).exists()
    assert source_path.read_bytes()==original
