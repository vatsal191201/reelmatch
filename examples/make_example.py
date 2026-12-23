#!/usr/bin/env python3
"""Paint a synthetic reference reel and a folder of synthetic "your clips"."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from synth import Scene, caption, make_clip, make_reel

CUTS = [48, 72, 96, 132, 168, 204]  # frames at 30 fps; 0.4 s grid = 150 BPM


def reference(out):
    sc = [Scene("hills", "sunset", 1), Scene("city", "night", 2), Scene("sea", "day", 3), Scene("market", "dawn", 4),
          Scene("hills", "mist", 5), Scene("city", "sunset", 6), Scene("sea", "sunset", 7)]
    shots = [dict(scene=sc[0], frames=48, zoom=(1, 1.14)), dict(scene=sc[1], frames=24, pan=(.35, 0)),
             dict(scene=sc[2], frames=24, enter=("whip", 8)), dict(scene=sc[3], frames=36),
             dict(scene=sc[4], frames=36, enter=("dissolve", 12)), dict(scene=sc[5], frames=36, enter=("flash", 6), zoom=(1.1, 1)),
             dict(scene=sc[6], frames=36)]
    words = [caption("a", "Golden hour club", 6, 72, .28, .046),
             caption("b", "no plans\njust roads", 98, 160, .7, .036),
             caption("c", "SEE YOU THERE", 206, 238, .2, .036, box="#ffffff", color="#141414", shadow=False)]
    return make_reel(out, shots, texts=words, bpm=150)


def clips(folder):
    """Mixed sizes and frame rates, good and spoiled takes, sideways and HDR files."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("phone_ridge.mp4", ("hills", "day", 21), 4, (540, 960), "30", dict(zoom=(1, 1.1))),
        ("drone_coast.mp4", ("sea", "dawn", 22), 5, (1280, 720), "25", dict(pan=(.5, 0))),
        ("camera_street.mp4", ("city", "day", 23), 4, (960, 540), "24", dict(pan=(-.5, 0), tone=True)),
        ("phone_stalls.mp4", ("market", "day", 24), 3, (540, 960), "60", dict()),
        ("phone_sideways.mp4", ("hills", "dawn", 25), 3, (960, 540), "30000/1001", dict(rotate=True)),
        ("hdr_evening.mp4", ("city", "sunset", 26), 3, (540, 960), "30", dict(hdr=True)),
        ("camera_bay.mp4", ("sea", "sunset", 27), 3, (720, 720), "50", dict(zoom=(1.1, 1))),
        ("bad_blurry.mp4", ("hills", "sunset", 28), 3, (540, 960), "30", dict(blur=9)),
        ("bad_shaky.mp4", ("market", "sunset", 29), 3, (540, 960), "30", dict(shake=.03)),
        ("bad_blown_out.mp4", ("sea", "mist", 30), 3, (540, 960), "30", dict(gain=2.4)),
    ]

    def make(job):
        name, (kind, sky, seed), secs, size, fps, kw = job
        shape = (2200, 1500) if size[0] > size[1] and not kw.get("rotate") else (1500, 2000)
        make_clip(folder / name, Scene(kind, sky, seed, shape), secs, size, fps, seed=seed, **kw)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(make, jobs))
    return [j[0] for j in jobs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).parent / "work"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    print("reference cuts:", reference(out / "reference.mp4"))
    print("clips:", ", ".join(clips(out / "clips")))
