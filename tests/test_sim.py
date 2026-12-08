import numpy as np
import pytest
from racing.sim import Track, World, MAPS, OBS

@pytest.mark.parametrize("key",MAPS)
def test_track_and_world(key):
    track=Track(key); world=World(track,32,seed=5)
    assert track.total>500
    assert world.observe().shape==(32,OBS)
    for _ in range(100):
        obs,r,done,info=world.step(np.zeros((32,2),np.float32))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        assert not done.any()

def test_seed_and_crash():
    a=World(Track("oval"),8,42); b=World(Track("oval"),8,42)
    np.testing.assert_array_equal(a.pos,b.pos)
    a.pos[:]=[0,0]
    _,_,done,info=a.step(np.zeros((8,2)))
    assert done.all() and info["crash"].all()

def test_forward_progress():
    w=World(Track("oval"),1); w.reset(randomize=False)
    for _ in range(10): w.step([[0,1]])
    assert w.progress[0]>0

def test_finish():
    w=World(Track("oval"),1,goal_laps=1)
    w.progress[:]=w.track.total+1
    _,_,done,info=w.step([[0,0]])
    assert done[0] and info["finish"][0]
