"""Edit plans, projects and versions.

projects/<name>/
  reference/          proxy.mp4, edit_plan.json (the empty pattern), recipe.json (the same as layers), frames/
  index.json          every usable moment in the user's clips
  edits/vN/           edit_plan.json, reel.mp4, check/
  edits/state.json    which version is current
"""
import copy
import json
import os
import re
from fractions import Fraction
from pathlib import Path

from .cli import ToolError

ROOT = Path(__file__).resolve().parents[2]
TRANSITIONS = {"cut", "dissolve", "whip", "flash", "zoom", "fade_black"}


def projects_dir():
    return Path(os.environ.get("REELMATCH_PROJECTS", ROOT / "projects"))


class Project:
    def __init__(self, name, create=False):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", name or ""):
            raise ToolError(f"Project name {name!r} won't work", "Use letters, numbers, spaces, - and _.")
        self.name, self.dir = name, projects_dir() / name
        if create:
            self.dir.mkdir(parents=True, exist_ok=True)
        elif not self.dir.is_dir():
            raise ToolError(f"No project called {name!r}", "Start with /match or /talk.")
        self.reference = self.dir / "reference"
        self.index = self.dir / "index.json"
        self.edits = self.dir / "edits"

    @property
    def recipe(self):
        """The reference as layers. When it is there and says so, it is what assemble uses."""
        return self.reference / "recipe.json"

    @property
    def pattern(self):
        return self.reference / "edit_plan.json"

    def versions(self):
        if not self.edits.is_dir():
            return []
        return sorted(int(p.name[1:]) for p in self.edits.iterdir() if re.fullmatch(r"v\d+", p.name))

    def current(self):
        state = self.edits / "state.json"
        if not state.exists():
            raise ToolError("There is no edit yet", "Run assemble first.")
        return read_json(state)["current"]

    def version_dir(self, n=None):
        n = self.current() if n is None else int(n)
        d = self.edits / f"v{n}"
        if not (d / "edit_plan.json").exists():
            raise ToolError(f"There is no version {n}", f"Existing versions: {self.versions()}")
        return d

    def load(self, n=None):
        return load_plan(self.version_dir(n) / "edit_plan.json")

    def save_version(self, plan, note, parent=None):
        """Write a new version folder. It becomes current only once rendered (set_current)."""
        n = max(self.versions(), default=0) + 1
        plan = copy.deepcopy(plan)
        plan.update(version=n, parent=parent, note=note)
        validate(plan)
        d = self.edits / f"v{n}"
        d.mkdir(parents=True)
        write_json(d / "edit_plan.json", plan)
        return n, d, plan

    def set_current(self, n):
        write_json(self.edits / "state.json", {"current": n})


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ToolError(f"Missing file: {path}")
    except json.JSONDecodeError as e:
        raise ToolError(f"{path} is not valid JSON: {e}")


def write_json(path, data):
    from .cli import _plain
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_plain), encoding="utf-8")
    tmp.replace(path)


def load_plan(path):
    plan = read_json(path)
    validate(plan)
    return plan


def fps_of(plan):
    return Fraction(plan["output"]["fps"])


def layered(plan):
    """A recipe made of layers (schema 3, see scene.py) rather than a row of shots."""
    return plan.get("schema") == 3


def total_frames(plan):
    if layered(plan):
        return plan["frames"]
    return plan["shots"][-1]["end_frame"]


def refresh_times(plan):
    """Frames are the truth; the seconds are there for people to read."""
    fps = float(fps_of(plan))
    if layered(plan):
        plan["duration"] = round(plan["frames"] / fps, 4)
        return plan
    for s in plan["shots"]:
        s["start"], s["end"] = round(s["start_frame"] / fps, 4), round(s["end_frame"] / fps, 4)
        s["duration"] = round((s["end_frame"] - s["start_frame"]) / fps, 4)
    for t in plan["texts"]:
        t["start"], t["end"] = round(t["start_frame"] / fps, 4), round(t["end_frame"] / fps, 4)
    for e in plan.get("effects", []):
        e["start"], e["end"] = round(e["start_frame"] / fps, 4), round(e["end_frame"] / fps, 4)
    plan["duration"] = round(total_frames(plan) / fps, 4)
    return plan


def validate(plan):
    if layered(plan):
        from . import scene
        return scene.validate(plan)

    def bad(msg):
        raise ToolError(f"The edit plan is broken: {msg}", "Fix edit_plan.json or go back a version.")
    for key in ("schema", "output", "shots", "texts"):
        if key not in plan:
            bad(f"no {key!r}")
    out = plan["output"]
    if out["width"] % 2 or out["height"] % 2:
        bad("output size must be even")
    if out.get("audio", "none") not in ("none", "clips"):
        bad("output.audio must be 'none' or 'clips'")
    if not plan["shots"]:
        bad("it has no shots")
    at = 0
    for s in plan["shots"]:
        if s["start_frame"] != at or s["end_frame"] <= at:
            bad(f"shot {s['id']} does not start where the last one ended")
        at = s["end_frame"]
        if s["transition_in"]["type"] not in TRANSITIONS:
            bad(f"shot {s['id']} has unknown transition {s['transition_in']['type']!r}")
    for t in plan["texts"]:
        if not 0 <= t["start_frame"] < t["end_frame"] <= at:
            bad(f"text {t['id']} runs outside the video")
    for e in plan.get("effects", []):
        if not 0 <= e["start_frame"] < e["end_frame"] <= at:
            bad(f"effect {e.get('id', e['type'])} runs outside the video")
    ids = [t["id"] for t in plan["texts"]]
    if len(set(ids)) != len(ids):
        bad("two texts share an id")


def renumber(plan):
    for i, s in enumerate(plan["shots"], 1):
        s["id"] = i
    return plan


def shift_effects(plan, move):
    """Move every frame number inside the effects; what no longer lasts a frame is removed."""
    keep = []
    for e in plan.get("effects", []):
        for part in (e, e.get("subline") or {}, *e.get("tiles", []), *e.get("words", [])):
            for key in ("start_frame", "end_frame", "peak_frame", "seen_at", "letters_from", "letters_to"):
                if part.get(key) is not None:
                    part[key] = move(part[key])
        if "words" in e:
            e["words"] = [w for w in e["words"] if w["end_frame"] > w["start_frame"]]
        if e["end_frame"] > e["start_frame"]:
            keep.append(e)
    if "effects" in plan:
        plan["effects"] = keep


def resize_shot(plan, index, frames):
    """Change one shot's length (0 removes it); later shots and texts ripple."""
    shots = plan["shots"]
    a, b = shots[index]["start_frame"], shots[index]["end_frame"]
    delta = frames - (b - a)
    end = a + frames

    def move(f):  # where an old frame boundary lands in the new timeline
        if f >= b:
            return f + delta
        return min(f, end)
    for t in plan["texts"]:
        t["start_frame"], t["end_frame"] = move(t["start_frame"]), move(t["end_frame"])
    shift_effects(plan, move)
    lost = [t["id"] for t in plan["texts"] if t["end_frame"] <= t["start_frame"]]
    plan["texts"] = [t for t in plan["texts"] if t["end_frame"] > t["start_frame"]]
    shots[index]["end_frame"] = end
    for s in shots[index + 1:]:
        s["start_frame"] += delta
        s["end_frame"] += delta
    if frames == 0:
        del shots[index]
        if not shots:
            raise ToolError("That would remove the only shot")
        if index == 0:
            shots[0]["transition_in"] = {"type": "cut", "frames": 0}
    renumber(plan)
    refresh_times(plan)
    return lost
