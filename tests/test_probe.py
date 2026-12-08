from scripts.probe_python import version_ok

def test_version_range():
    assert version_ok("2.8.0+cu126",(2,5,0),(3,0,0))
    assert not version_ok("2.4.0",(2,5,0),(3,0,0))
    assert not version_ok("3.0.0",(2,5,0),(3,0,0))
    assert not version_ok(None,(2,5,0),(3,0,0))
