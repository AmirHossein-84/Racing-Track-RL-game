"""Read-only interpreter diagnostics. Syntax intentionally works on Python 3.4."""
import sys
import os
import json
import struct
import platform
import sysconfig
import re

def version_ok(version, minimum, upper):
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version or "")
    if not match:
        return False
    parts = tuple(int(x or 0) for x in match.groups())
    return minimum <= parts < upper

def main():
    v = sys.version_info[:3]
    info = {"version": ".".join(map(str, v)), "minor": v[1],
            "exe": sys.executable, "base": getattr(sys, "_base_executable", sys.executable),
            "venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
            "bits": struct.calcsize("P") * 8,
            "eligible": False, "packages": {}, "cuda": False, "cuda_version": None,
            "reason": ""}
    if not ((3, 11) <= v[:2] <= (3, 14)):
        info["reason"] = "Unsupported Python version (requires 3.11-3.14)"
    elif info["bits"] != 64 or platform.machine().lower() not in ("amd64", "x86_64"):
        info["reason"] = "Requires 64-bit x86 CPython"
    elif platform.python_implementation() != "CPython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
        info["reason"] = "Requires standard CPython (not free-threaded)"
    else:
        info["eligible"] = True
        from importlib import metadata, import_module
        from contextlib import redirect_stdout, redirect_stderr
        import io
        requirements = (("numpy","numpy",(1,26,0),(3,0,0)),
                        ("pygame-ce","pygame",(2,5,0),(3,0,0)),
                        ("torch","torch",(2,5,0),(3,0,0)),
                        ("pytest","pytest",(8,0,0),(10,0,0)))
        for name,module,minimum,upper in requirements:
            record={"version":None,"ok":False,"error":""}
            try:
                record["version"]=metadata.version(name)
                if not version_ok(record["version"],minimum,upper):
                    raise RuntimeError("Version outside supported range")
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    mod=import_module(module)
                    if name=="pygame-ce" and not getattr(mod,"IS_CE",False):
                        raise RuntimeError("pygame-ce is shadowed by standard pygame")
                    if name=="numpy":
                        mod.zeros(1)
                    if name=="torch":
                        mod.zeros(1)
                        info["cuda_version"]=mod.version.cuda
                        try:
                            info["cuda"]=bool(mod.cuda.is_available())
                            if info["cuda"]:
                                mod.zeros(1,device="cuda")
                                mod.cuda.synchronize()
                        except Exception:
                            info["cuda"]=False
                record["ok"]=True
            except Exception as exc:
                record["error"]=str(exc)
            info["packages"][name]=record
    print(json.dumps(info))

if __name__=="__main__":
    main()
