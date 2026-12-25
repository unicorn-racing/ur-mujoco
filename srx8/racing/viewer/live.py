"""Run drivers in real time and watch them in the browser.

    python -m racing.viewer.live ASSETS pure_pursuit "pure_pursuit?speed=3"      each driver alone (ghost cars)
    python -m racing.viewer.live ASSETS --race pure_pursuit "pure_pursuit?speed=1.5"   they see and hit each other
    options: --track FOLDER  --walls  --friction 0.8  --host 127.0.0.1  --port 8890

The drivers are the same as for racing.compare. From another computer: see racing/viewer/drive.py (two ports).
The clock runs only while a page is open.
"""
import argparse

from racing import core
from racing.viewer.session import Session


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("assets")
    a.add_argument("drivers", nargs="+")
    a.add_argument("--race", action="store_true")
    a.add_argument("--track")
    a.add_argument("--walls", action="store_true", help="walls on both road edges")
    a.add_argument("--friction", type=float)
    a.add_argument("--no-noise", action="store_true")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int)
    a.add_argument("--no-browser", action="store_true", help="do not open the page (it opens by itself on Windows)")
    a = a.parse_args()
    session = Session(a.assets, [core.load(d) for d in a.drivers], a.drivers, race=a.race, track=a.track, scene="track_wall" if a.walls else None, noise=not a.no_noise, friction=a.friction)
    session.run(a.host, a.port, no_browser=a.no_browser)


if __name__ == "__main__":
    main()
