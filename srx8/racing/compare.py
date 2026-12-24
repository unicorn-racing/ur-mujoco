"""Drive algorithms one after the other under the same conditions and print one table.

    python -m racing.compare ASSETS pure_pursuit stanley "pure_pursuit?speed=3" [--track FOLDER] [--seconds 60] [--cars 16] [--save runs/]
    python -m racing.compare ASSETS --race pure_pursuit stanley            the drivers race against each other
"""
import argparse
import json
from pathlib import Path

from racing import core

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("drivers", nargs="+")
    a.add_argument("--race", action="store_true")
    a.add_argument("--track")
    a.add_argument("--seconds", type=float, default=60)
    a.add_argument("--cars", type=int, default=16)
    a.add_argument("--friction", type=float)
    a.add_argument("--no-noise", action="store_true")
    a.add_argument("--renderer", default="egl")
    a.add_argument("--save", type=Path, help="folder for the logs (one .npz per run, open them with the viewer)")
    a = a.parse_args()
    kw = dict(track=a.track, cars=a.cars, seconds=a.seconds, noise=not a.no_noise, friction=a.friction, renderer=a.renderer)
    rows = []
    for group in ([a.drivers] if a.race else [[d] for d in a.drivers]):
        r = core.run([core.load(d) for d in group], a.assets, names=group, **kw)
        rows += r.summary()
        if a.save:
            print("log:", r.save(a.save / ("-vs-".join(g.replace("?", "_").replace(":", "_").replace(",", "_").replace("/", "_") for g in group) + ".npz")))
    print(core.table(rows))
    if a.save:
        (a.save / "table.json").write_text(json.dumps(rows, indent=1))
