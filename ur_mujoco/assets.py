"""Download files that are too big for this repository (the lab hall, the car's meshes) from the GitHub releases.

    ur-mujoco fetch-hall                  # -> ~/.local/share/ur-mujoco/hall_v2 (or $UR_MUJOCO_ASSETS/hall_v2)
    ur-mujoco fetch-car                   # -> ~/.local/share/ur-mujoco/car_unicorn_5
    ur-mujoco fetch-hall --file FILE      # from a downloaded archive instead

The archive is checked against the sha256 pinned below before anything is unpacked. ``tools/pack_hall.py`` makes the
archive from the output of ``tools/convert_hall.py`` / ``tools/convert_car.py`` (which need usd-core and sim-assets;
fetching needs neither).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request

from .world.hall import assets_root

RELEASES = "https://github.com/unicorn-racing/ur-mujoco/releases/download"
HALLS = {
    "hall_v2": {
        "tag": "assets-hall_v2-2",
        "file": "sim-lite-hall_v2-2.tar.gz",
        "sha256": "3ad53c241047b2595b422608a2101f6d2be060d755d5992ce2634b317777486b",
        "source": "sim-assets ef997c4 hall_v2/hall_v2_flat.usda, converted by tools/convert_hall.py (double-sided triangles)",
        "manifest": "hall.json",
    },
}
CARS = {
    "car_unicorn_5": {
        "tag": "assets-car_unicorn_5-3",
        "file": "sim-lite-car_unicorn_5-3.tar.gz",
        "sha256": "9a5d11626f572571a1c89337e5fe2a5d376373badcaebb47f07a331753183d62",
        "source": "sim-assets c6ab69c (lite/detection-box) car/vehicles/UNICORN/UNICORN_5.usd + car/devices/detection_box, converted by tools/convert_car.py (about 41k triangles; closed detection box with the logo; camera and NUC as plain stand-ins, the camera on the box; no Mid-360)",
        "manifest": "car.json",
    },
}
ASSETS = {**HALLS, **CARS}


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_members(tar: tarfile.TarFile, top: str):
    for m in tar.getmembers():
        parts = m.name.split("/")
        if m.name.startswith("/") or ".." in parts or parts[0] != top or not (m.isfile() or m.isdir()):
            raise ValueError(f"unexpected entry in the archive: {m.name!r}")
        yield m


def install_archive(archive: str, name: str, sha256: str | None, dest_root: str | None = None, manifest: str = "hall.json") -> str:
    """Check ``archive`` against ``sha256`` (None = do not check), unpack ``<name>/`` into ``dest_root``; returns the folder."""
    if sha256 is not None:
        got = sha256_of(archive)
        if got != sha256:
            raise ValueError(f"{archive}: sha256 {got} does not match the expected {sha256}")
    dest_root = dest_root or assets_root()
    os.makedirs(dest_root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=f".{name}-", dir=dest_root)
    try:
        with tarfile.open(archive, "r:*") as tar:
            members = list(_safe_members(tar, name))
            try:
                tar.extractall(tmp, members=members, filter="data")
            except TypeError:                                   # Python < 3.10.12 / 3.11.4: no filter argument
                tar.extractall(tmp, members=members)
        if not os.path.isfile(os.path.join(tmp, name, manifest)):
            raise ValueError(f"{archive}: no {name}/{manifest} inside")
        final = os.path.join(dest_root, name)
        if os.path.isdir(final):
            shutil.rmtree(final)
        os.replace(os.path.join(tmp, name), final)
        return final
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fetch(name: str, file: str | None = None, url: str | None = None, dest_root: str | None = None) -> str:
    """Download (or take ``file``), check and unpack an asset (a hall or a car). Returns its folder."""
    if name not in ASSETS:
        raise ValueError(f"unknown asset {name!r}: one of {sorted(ASSETS)}")
    info = ASSETS[name]
    if file is not None:
        return install_archive(file, name, info["sha256"], dest_root, info["manifest"])
    url = url or f"{RELEASES}/{info['tag']}/{info['file']}"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, info["file"])
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
        return install_archive(path, name, info["sha256"], dest_root, info["manifest"])


def fetch_hall(name: str = "hall_v2", file: str | None = None, url: str | None = None, dest_root: str | None = None) -> str:
    if name not in HALLS:
        raise ValueError(f"unknown hall {name!r}: one of {sorted(HALLS)}")
    return fetch(name, file, url, dest_root)


def fetch_car(name: str = "car_unicorn_5", file: str | None = None, url: str | None = None, dest_root: str | None = None) -> str:
    if name not in CARS:
        raise ValueError(f"unknown car {name!r}: one of {sorted(CARS)}")
    return fetch(name, file, url, dest_root)
