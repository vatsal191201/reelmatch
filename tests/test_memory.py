"""ReelMatch runs on ordinary laptops: a 15-second reel with every effect must stay under 2 GB, phone-sized clips included."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import layered
import pytest
from conftest import ROOT
from synth import Scene, make_clip, make_reel

from rm_core import media

LIMIT = 2000  # MB, for the tool and everything it starts
pytestmark = [pytest.mark.xdist_group("models"), pytest.mark.skipif(not Path("/proc/self/statm").exists(), reason="reads memory from /proc")]


def tree(root):
    """Memory in MB held by a process and all its descendants."""
    parent, held = {}, {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                parent[int(p.name)] = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
                held[int(p.name)] = int((p / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
            except (OSError, IndexError):
                pass
    total = 0
    for pid in held:
        up = pid
        while up in parent and up != root:
            up = parent[up]
        total += held[pid] if up == root else 0
    return total


def peak(name, *args, projects):
    p = subprocess.Popen([sys.executable, str(ROOT / "tools" / f"{name}.py"), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         env={**os.environ, "REELMATCH_PROJECTS": str(projects)})
    most, over = [0], threading.Event()

    def watch():
        while not over.is_set():
            most[0] = max(most[0], tree(p.pid))
            time.sleep(.1)
    t = threading.Thread(target=watch)
    t.start()
    said = p.communicate()[0]
    over.set()
    t.join()
    out = json.loads(said)
    assert out["ok"], out
    print(f"{name}: {most[0]:.0f} MB")
    return most[0]


def test_a_fifteen_second_reel_stays_under_2_gb(tmp_path):
    scenes = [Scene(k, "day", i, (2000, 1400)) for i, k in enumerate(("hills", "city", "sea"))]
    make_reel(tmp_path / "ref.mp4", [dict(scene=scenes[i % 3], frames=n) for i, n in enumerate((100, 75, 75, 50, 75))], size=(1440, 1080))
    assert peak("analyze_reference", tmp_path / "ref.mp4", "--project", "p", projects=tmp_path) < LIMIT
    # The template's effects, on clips as a phone records them: 4K, 60 fps, 10 bit HDR.
    f = tmp_path / "p" / "reference" / "edit_plan.json"
    plan = json.loads(f.read_text())
    flash = lambda i, a, b: {"type": "object_flash", "id": f"e{i}", "start_frame": a, "end_frame": b, "color": "#e5e4e0", "x": .3, "y": .5, "w": .2, "h": .2, "area": .02, "pieces": 1}
    plan["effects"] = [{"type": "title", "id": "title", "text": "", "reference_text": "WORD", "start_frame": 8, "end_frame": 90, "x": .5, "y": .3, "w": .5, "h": .12, "color": "#600000",
                        "font": "heavy", "entrance": "drop", "path": [-.2, -.05], "behind": True, "anchor": {"to": "screen"}},
                       flash(1, 30, 33), flash(2, 33, 36), flash(3, 110, 113), {"type": "silhouette", "id": "e4", "start_frame": 165, "end_frame": plan["shots"][2]["start_frame"], "color": "#e5e4e0"}]
    f.write_text(json.dumps(plan))
    (tmp_path / "clips").mkdir()
    for i, s in enumerate(scenes):
        make_clip(tmp_path / f"c{i}.mp4", s, 6, (1920, 1080), "30")
        media.run(["ffmpeg", "-v", "error", "-y", "-i", tmp_path / f"c{i}.mp4", "-vf", "scale=3840:2160,fps=60,format=yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                   "log-level=error:keyint=60:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc", tmp_path / "clips" / f"c{i}.mov"])
    assert peak("index_clips", tmp_path / "clips", "--project", "p", projects=tmp_path) < LIMIT
    assert peak("assemble", "--project", "p", "--title", "RIVER", projects=tmp_path) < LIMIT


def test_an_edit_made_of_layers_stays_under_4_gb(tmp_path):
    """A full-size split screen with a new picture every few frames, filled from phone clips."""
    layered.write(tmp_path / "ref.mp4", "tiles", size=(1920, 1080))
    assert peak("analyze_reference", tmp_path / "ref.mp4", "--project", "p", projects=tmp_path) < 4000
    assert peak("recipe", "--project", "p", projects=tmp_path) < 4000
    (tmp_path / "clips").mkdir()
    for i, k in enumerate(("hills", "city", "sea", "hills")):
        make_clip(tmp_path / f"c{i}.mp4", Scene(k, "day", i, (2000, 1400)), 6, (1920, 1080), "30")
        media.run(["ffmpeg", "-v", "error", "-y", "-i", tmp_path / f"c{i}.mp4", "-vf", "scale=3840:2160,fps=60,format=yuv420p10le", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params",
                   "log-level=error:keyint=60:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc", tmp_path / "clips" / f"c{i}.mov"])
    assert peak("index_clips", tmp_path / "clips", "--project", "p", projects=tmp_path) < 4000
    assert peak("assemble", "--project", "p", projects=tmp_path) < 4000
