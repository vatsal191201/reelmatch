"""One test for every fault that got the first version sent back."""
import cv2
import numpy as np
import pytest
from synth import Scene, caption, make_clip, make_reel

import analyze_reference
from assemble import snap_cuts, upright
from rm_core import audio, footage, media, notes, render, subject, text, vision
from rm_core.plan import refresh_times

pytestmark = pytest.mark.xdist_group("models")


def clip(name, topic, light="a photo taken on a bright day", people=0, quality=.6, seconds=12):
    """An indexed clip that shows `topic`, without filming one."""
    n = seconds * footage.RATE
    v = subject.unit(subject.unit(vision.words("a photo of " + topic)) + 1.2 * subject.unit(vision.words(light)))
    flat = lambda x: [x] * n
    tracks = {k: flat(0.0) for k in ("sharp", "light", "dx", "dy", "energy", "face", "change", "cut", "warm")} | {k: flat(.5) for k in ("fx", "fy", "bright")}
    tracks |= {"scale": flat(1.0), "steady": flat(1.0), "quality": flat(quality)}
    look = {"people": people, "size": .6 if people else 0.0, "px": .5, "py": .5}
    return {"path": f"/{name}.mp4", "name": name, "duration": float(seconds), "width": 1920, "height": 1080, "tracks": tracks,
            "seen": [{"t": float(t), **look} for t in range(seconds)], "vectors": footage.pack(np.repeat(v[None], seconds, 0))}


def pattern(lengths, effects=(), fps=25):
    at, shots = 0, []
    for i, n in enumerate(lengths, 1):
        shots.append({"id": i, "start_frame": at, "end_frame": at + n, "transition_in": {"type": "cut", "frames": 0}, "clip": None,
                      "motion": {"label": "static", "zoom": 1.0, "pan_x": 0, "pan_y": 0, "energy": 0.0}, "framing": {"person": False, "people": 0, "size": 0.0, "x": .5}})
        at += n
    return refresh_times({"schema": 2, "kind": "edit", "output": {"width": 1440, "height": 1080, "fps": str(fps), "audio": "none"}, "shots": shots, "texts": [], "effects": list(effects)})


BEACH, HILLS = "the beach and the sea", "mountains and forest"
SUNSET, NIGHT = "a photo of a sunset or sunrise", "a dark photo at night"


def test_shots_are_chosen_by_what_they_show():
    """A sharper mountain clip must not land in a beach reel."""
    clips = [clip(f"beach{i}", BEACH) for i in range(6)] + [clip("mountain", HILLS, quality=.95)]
    plan = pattern([30] * 6)
    footage.fill(plan, clips)
    assert plan["subject"] == BEACH and "/mountain.mp4" not in [s["clip"]["path"] for s in plan["shots"]]
    plan = pattern([30] * 6)
    footage.fill(plan, clips, "mountains and forest")  # unless the user says that is the story
    assert "/mountain.mp4" in [s["clip"]["path"] for s in plan["shots"]]


def test_the_day_runs_forwards():
    clips = [clip(f"{n}{i}", BEACH, l, quality=q) for i in range(3) for n, l, q in (("night", NIGHT, .9), ("sunset", SUNSET, .7), ("day", "a photo taken on a bright day", .5))]
    plan = pattern([25] * 9)
    footage.fill(plan, clips)
    order = [["day", "sunset", "night"].index(s["clip"]["path"].strip("/").rstrip("0123456789.mp4")) for s in plan["shots"]]
    assert order == sorted(order) and set(order) == {0, 1, 2}, order


def test_only_a_rapid_burst_may_jump_about_the_day():
    clips = [clip(f"day{i}", BEACH) for i in range(3)] + [clip(f"sunset{i}", BEACH, SUNSET) for i in range(3)]
    plan = pattern([40, 5, 4, 5, 40, 40] + [3] * 8)
    lights = footage.story_light(plan, footage.understand(clips))
    assert lights[:6] == [0, 0, 0, 0, 1, 1] and lights[6:] == [None] * 8, lights


def test_the_shot_after_a_silhouette_opens_on_a_person():
    clips = [clip(f"sea{i}", BEACH, quality=.9) for i in range(4)] + [clip("friend", BEACH, people=1, quality=.5)]
    plan = pattern([25, 25, 25], [{"type": "silhouette", "id": "e1", "start_frame": 40, "end_frame": 50}])
    footage.fill(plan, clips)
    assert plan["shots"][2]["clip"]["path"] == "/friend.mp4"


def test_signs_in_the_scene_are_not_captions(tmp_path):
    """A shop sign sliding past with the camera, and a caption laid on top."""
    s = Scene("city", "night", 3, (1500, 2000))
    im = np.ascontiguousarray(s.im)
    cv2.rectangle(im, (450, 900), (1050, 1060), (60, 90, 40), -1)
    cv2.putText(im, "BAKERY", (480, 1020), cv2.FONT_HERSHEY_DUPLEX, 4, (90, 200, 230), 10, cv2.LINE_AA)
    s.im = im
    make_reel(tmp_path / "r.mp4", [dict(scene=s, frames=50, pan=(.25, 0)), dict(scene=Scene("sea", "day", 4), frames=40)], size=(540, 960),
              texts=[caption("a", "nobody sleeps", 10, 80, y=.25, size=.05)])
    plan, _ = analyze_reference.analyse(tmp_path / "r.mp4", want_effects=False)
    assert ["".join(t["reference_text"].split()) for t in plan["texts"]] == ["nobodysleeps"]
    assert any("BAK" in w["text"] for w in plan["scene_writing"])


def test_a_wide_clip_can_be_aimed_up_and_down(tmp_path):
    """In an upright frame a wide clip used its full height, so aiming higher or lower did nothing."""
    make_clip(tmp_path / "wide.mp4", Scene("hills", "day", 5, (2200, 1500)), 1, (1280, 720), "25")
    plan = pattern([10])
    plan["output"].update(width=540, height=960)
    first = lambda: next(render.Shot(plan["shots"][0], plan, 0, 0, tmp_path).frames).astype(int)
    plan["shots"][0]["clip"] = {"path": str(tmp_path / "wide.mp4"), "in": 0.0, "speed": 1.0, "zoom": [1.0, 1.0], "focus_x": .5, "focus_y": .5}
    pictures = {}
    for y in (.5, .3, .7):
        notes.apply(plan, [], f"focus 1 0.5 {y}")
        pictures[y] = first()
    assert np.abs(pictures[.3] - pictures[.5]).mean() > 4 and np.abs(pictures[.3] - pictures[.7]).mean() > 4
    assert plan["shots"][0]["clip"]["crop"] <= 1.35
    notes.apply(plan, [], "focus 1 0.5 0.5")
    assert plan["shots"][0]["clip"]["crop"] == 1.0


def test_beat_follows_the_cuts_when_they_share_a_phase():
    """The tracker sat 0.27 s late, sure of itself, on a reel whose every cut was on the beat."""
    cuts = [.5 * k for k in range(1, 12)]
    late = {"tempo_bpm": 120.0, "beats": [round(.23 + .5 * k, 4) for k in range(12)], "confidence": .95}
    fixed = audio.settle_phase(late, cuts, 6.0)
    assert max(min(abs(c - b) for b in fixed["beats"]) for c in cuts) < .02 and fixed["phase_from_cuts"]
    loose = [.31, .9, 1.77, 2.02, 3.4, 4.13]  # cuts that follow nothing leave the tracker alone
    assert audio.settle_phase(late, loose, 6.0) == late


def test_cuts_are_not_pulled_to_a_beat_the_reference_ignores():
    plan = pattern([30, 3, 3, 3, 30, 30])
    plan["beat"] = {"beats": [k * .36 for k in range(20)], "confidence": .9, "cuts_on_beat": .4}
    before = [s["end_frame"] for s in plan["shots"]]
    assert snap_cuts(plan, 1) == 0 and [s["end_frame"] for s in plan["shots"]] == before
    plan["beat"]["cuts_on_beat"] = .9
    snap_cuts(plan, 1)
    assert [s["end_frame"] - s["start_frame"] for s in plan["shots"][1:4]] == [3, 3, 3]  # a burst keeps its rhythm


def test_bigger_text_keeps_its_lines_or_says_so():
    plan = pattern([50])
    plan["output"].update(width=1080, height=1920)
    plan["texts"] = [caption("t1", "slow days, loud nights", 0, 40, size=.036)]
    lines = text.line_count(plan["texts"][0], 1080, 1920)
    said = notes.apply(plan, [], "text t1 size=x2")
    t = plan["texts"][0]
    assert text.line_count(t, 1080, 1920) == lines == 1 and .036 < t["size"] < .072 and "another line" in said
    said = notes.apply(plan, [], "text t1 size=x0.8")
    assert "another line" not in said


def test_the_reference_keeps_its_shape_unless_asked(tmp_path):
    shape = lambda w, h: analyze_reference.shape({"width": w, "height": h})
    assert shape(1440, 1080) == (1440, 1080) and shape(576, 1024) == (1080, 1920) and shape(1080, 1350) == (1080, 1350) and shape(3840, 2160) == (1920, 1080)
    plan = pattern([10], [{"type": "title", "id": "title", "h": .126, "start_frame": 0, "end_frame": 10, "subline": {"size": .06}}])
    upright(plan)
    assert (plan["output"]["width"], plan["output"]["height"]) == (1080, 1920)
    assert media.even(plan["effects"][0]["h"] * 1920) < 140


def test_heads_stay_in_the_frame_and_the_reel_ends_on_someone():
    clips = [clip("whole", BEACH, people=1, quality=.5), clip("headless", BEACH, people=1, quality=.9)] + [clip(f"sea{i}", BEACH, quality=.9) for i in range(3)]
    for s in clips[1]["seen"]:
        s["cut"] = True
    plan = pattern([25, 25, 25])
    plan["shots"][-1]["framing"] = {"person": True, "people": 1, "size": .6, "x": .5}
    footage.fill(plan, clips)
    assert plan["shots"][-1]["clip"]["path"] == "/whole.mp4"
