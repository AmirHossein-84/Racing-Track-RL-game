"""Run a bounded real training experiment and report independent policy scores."""
import argparse
import json
import tempfile
import time
from pathlib import Path
import torch
from racing.ppo import Policy, Trainer, evaluate, load_policy
from racing.sim import MAPS, Track

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--map",choices=MAPS,default="oval")
    p.add_argument("--updates",type=int,default=20)
    p.add_argument("--agents",type=int,default=64)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--root",default=None)
    p.add_argument("--spawn",choices=("grid","mixed"),default="grid")
    p.add_argument("--layout",choices=("legacy","grand"),default="legacy")
    args=p.parse_args()
    if args.updates<1: p.error("--updates must be positive")
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    track=Track(args.map,args.layout)
    single_limit=900 if args.layout=='legacy' else 2600
    baseline=Policy().to(args.device)
    before=evaluate(baseline,track,seed=2027,limit=single_limit)
    with tempfile.TemporaryDirectory() as tmp:
        root=args.root or tmp
        trainer=Trainer(args.map,args.agents,args.device,args.seed,rate=0,root=root,max_updates=args.updates,spawn_mode=args.spawn,layout=args.layout)
        start=time.perf_counter(); trainer.start()
        try:
            while trainer.thread.is_alive():
                trainer.thread.join(1)
                s=trainer.snapshot
                print(f'{s["status"]} | {s["steps"]} steps | {s["updates"]} updates | reward {s["reward"]:.3f}',flush=True)
        finally:
            trainer.stop(); trainer.thread.join()
        if trainer.snapshot["status"]!="Stopped": raise RuntimeError(trainer.snapshot.get("error","Training failed"))
        champion,_=load_policy(args.map,root=root,device=args.device)
        after=evaluate(champion,track,seed=2027,limit=single_limit)
        race_score=evaluate(champion,track,seed=2027,limit=track.race_limit,goal_laps=3)
        result={"map":args.map,"device":args.device,"steps":trainer.snapshot["steps"],"updates":trainer.snapshot["updates"],"baseline_holdout_score":before,"champion_holdout_score":after,"three_lap_holdout_score":race_score,"spawn_mode":args.spawn,"layout":args.layout,"elapsed_seconds":round(time.perf_counter()-start,2)}
        print(json.dumps(result,indent=2))
        Path("benchmark-result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__=="__main__": main()
