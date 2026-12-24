"""env-steps/s without a network. One process per configuration set, JSON line per result.
    python bench.py ASSETS OUT.jsonl  PHYSICS LIDAR RENDERER  SENSORS(+)  N,N,..  [key=value ...]   keys: res=64x64 spp=1 noise=0 secs=2 tag=..."""
import json, sys, time
from pathlib import Path


def main():
    import torch, warp as wp
    from env import Env
    import os
    if os.environ.get("SRX_DEVICE"): wp.set_device(os.environ["SRX_DEVICE"])
    A, out, phys, lid, ren, sens, ns = sys.argv[1:8]; kw = dict(a.split("=") for a in sys.argv[8:]); secs = float(kw.get("secs", 2)); res = tuple(map(int, kw.get("res", "64x64").split("x")))
    for n in map(int, ns.split(",")):
        row = dict(physics=phys, lidar=lid, renderer=ren, sensors=sens, n=n, res=kw.get("res", "64x64"), spp=int(kw.get("spp", 1)), noise=int(kw.get("noise", 0)), shadows=int(kw.get("shadows", 0)), device=str(wp.get_device().name), tag=kw.get("tag", ""))
        try:
            e = Env(A, n, physics=phys, sensors=() if sens == "none" else sens.split("+"), renderer=ren, lidar=lid, res=res, spp=row["spp"], noise=bool(row["noise"]), shadows=bool(row["shadows"]))
            e.reset(); a = e.expert(); 
            for _ in range(8): e.step(e.expert())
            e.sync(); t0 = time.perf_counter(); k = 0; marks = []
            while True:
                for _ in range(5): e.step(e.expert())
                e.sync(); k += 5; marks.append(time.perf_counter() - t0)
                if marks[-1] > secs and k >= 20: break
            free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0); half = len(marks) // 2
            row.update(steps=k, sps=n * k / marks[-1], ms=1000 * marks[-1] / k, second_half_sps=n * 5 * (len(marks) - half) / (marks[-1] - (marks[half - 1] if half else 0)), gpu_used_gb=(total - free) / 2 ** 30, speed=float(e.out["state"][:, 0].mean())); e.close(); del e; torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception as x: row["error"] = f"{type(x).__name__}: {str(x)[:200]}"
        print(json.dumps(row), flush=True); open(out, "a").write(json.dumps(row) + "\n")


if __name__ == "__main__": main()
