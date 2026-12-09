"""Pack a converted hall or car (tools/convert_hall.py / convert_car.py output) into a release archive, print its sha256.

    python tools/pack_hall.py [--hall hall_v2] [--src DIR] [--version 1] [--out dist]

Writes ``<out>/ur-mujoco-<hall>-<version>.tar.gz`` and ``.sha256``. The archive is reproducible: files in sorted order,
mtime 0, owner 0, gzip header without a time stamp, so the same input gives the same sha256. Put that sha256 into
``ur_mujoco/assets.py`` (``HALLS``) and upload the archive to the release tag named there.
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ur_mujoco.assets import sha256_of  # noqa: E402
from ur_mujoco.world.hall import assets_root  # noqa: E402


def pack(src_root: str, hall: str, version: str, out: str) -> tuple[str, str]:
    src = os.path.join(src_root, hall)
    if not any(os.path.isfile(os.path.join(src, m)) for m in ("hall.json", "car.json")):
        raise FileNotFoundError(f"{src}: no hall.json or car.json; run tools/convert_hall.py or convert_car.py first")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"ur-mujoco-{hall}-{version}.tar.gz")
    entries = []
    for d, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(d, src_root)
        entries.append((rel, d, True))
        entries += [(os.path.join(rel, f), os.path.join(d, f), False) for f in sorted(files)]
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for arc, full, is_dir in sorted(entries):
            ti = tarfile.TarInfo(arc.replace(os.sep, "/"))
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            if is_dir:
                ti.type, ti.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(ti)
            else:
                ti.size, ti.mode = os.path.getsize(full), 0o644
                with open(full, "rb") as f:
                    tar.addfile(ti, f)
    digest = sha256_of(path)
    with open(path + ".sha256", "w") as f:
        f.write(f"{digest}  {os.path.basename(path)}\n")
    return path, digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hall", default="hall_v2", help="folder name: hall_v2, car_unicorn_5, ...")
    ap.add_argument("--src", default=assets_root())
    ap.add_argument("--version", default="1")
    ap.add_argument("--out", default="dist")
    a = ap.parse_args()
    path, digest = pack(a.src, a.hall, a.version, a.out)
    print(f"{path}  {os.path.getsize(path) / 1e6:.2f} MB\nsha256 {digest}")


if __name__ == "__main__":
    main()
