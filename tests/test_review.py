"""The reviewer's rules, on painted videos and on made-up measurements."""
import cv2
import numpy as np
import pytest
from synth import Scene, caption, make_reel

import review
from rm_core import subject, vision

pytestmark = pytest.mark.xdist_group("models")


def look(topic, light=None):
    v = subject.unit(vision.words("a photo of " + topic))
    return subject.unit(v + 1.2 * subject.unit(vision.words(light))) if light else v


@pytest.fixture
def reel():
    """A made-up measured video: ten one-second shots of the sea, nothing written on it."""
    shots = [{"id": i + 1, "start_frame": 25 * i, "end_frame": 25 * i + 25, "framing": {"size": 0}} for i in range(10)]
    return {"output": {"width": 1440, "height": 1080, "fps": "25"}, "shots": shots, "texts": [], "effects": []}


def judged(reel, monkeypatch, looks, frame=None, boxes=()):
    frames = [np.full((540, 720, 3), 30, np.uint8) if frame is None else frame] * 250
    each = iter(np.repeat(np.stack(looks), 2, 0).reshape(len(looks), 2, -1))
    monkeypatch.setattr(vision, "describe", lambda pictures: next(each))
    monkeypatch.setattr(vision, "detect", lambda f, floor=.35: [{"kind": "person", "score": .9, "box": b} for b in boxes])
    return review.judge(reel, reel, frames)


DAY, SUNSET, NIGHT = "a photo taken on a bright day", "a photo of a sunset or sunrise", "a dark photo at night"
SEA = "the beach and the sea"


def test_a_sound_edit_passes(reel, monkeypatch):
    r = judged(reel, monkeypatch, [look(SEA, DAY)] * 5 + [look(SEA, SUNSET)] * 3 + [look(SEA, NIGHT)] * 2)
    assert r["verdict"] == "pass", r


def test_a_mountain_in_a_beach_reel_fails(reel, monkeypatch):
    r = judged(reel, monkeypatch, [look(SEA)] * 4 + [look("mountains and forest")] + [look(SEA)] * 5)
    assert r["verdict"] == "fail" and "mountains" in r["must_fix"][0] and "4.0s" in r["must_fix"][0]


def test_a_scrambled_day_fails(reel, monkeypatch):
    r = judged(reel, monkeypatch, [look(SEA, l) for l in (DAY, SUNSET, DAY, NIGHT, DAY, SUNSET, DAY, NIGHT, DAY, SUNSET)])
    assert r["verdict"] == "fail" and "back and forth" in r["must_fix"][0]


def test_words_over_a_head_fail_but_a_title_behind_it_does_not(reel, monkeypatch):
    person = [(300, 150, 420, 530)]
    reel["texts"] = [{"reference_text": "here we are", "start_frame": 30, "end_frame": 60, "x": .5, "y": .33, "w": .5, "h": .07, "color": "#ffffff"}]
    r = judged(reel, monkeypatch, [look(SEA)] * 10, boxes=person)
    assert any("head" in f for f in r["must_fix"])
    reel["texts"][0]["y"] = .9
    assert judged(reel, monkeypatch, [look(SEA)] * 10, boxes=person)["verdict"] == "pass"
    reel["texts"] = []
    reel["effects"] = [{"type": "title", "behind": True, "reference_text": "RIVER", "start_frame": 30, "end_frame": 60, "x": .5, "y": .33, "w": .5, "h": .1}]
    assert judged(reel, monkeypatch, [look(SEA)] * 10, boxes=person)["verdict"] == "pass"


def test_a_wall_full_of_labels_searches_each_frame_once(reel, monkeypatch):
    """Dozens of labels on screen together once meant dozens of searches of the same frame, and the review never ended."""
    person = [(300, 150, 420, 530)]
    reel["texts"] = [{"reference_text": f"tile {i}", "start_frame": i % 40, "end_frame": 250 - i % 30, "x": .1 + .8 * (i % 9) / 8, "y": .9, "w": .08, "h": .03, "color": "#ffffff"} for i in range(90)]
    reel["texts"].append({"reference_text": "here we are", "start_frame": 30, "end_frame": 60, "x": .5, "y": .33, "w": .5, "h": .07, "color": "#ffffff"})
    calls = []
    looked = review.heads
    monkeypatch.setattr(review, "heads", lambda f: calls.append(1) or looked(f))
    r = judged(reel, monkeypatch, [look(SEA)] * 10, boxes=person)
    assert len(calls) <= 250 and sum("head" in f for f in r["must_fix"]) == 1


def test_faint_words_fail(reel, monkeypatch):
    reel["texts"] = [{"reference_text": "hello", "start_frame": 0, "end_frame": 60, "x": .5, "y": .5, "w": .4, "h": .1, "color": "#ffffff"}]
    pale = np.full((540, 720, 3), 190, np.uint8)
    assert any("stand out" in f for f in judged(reel, monkeypatch, [look(SEA)] * 10, frame=pale)["must_fix"])


def test_it_needs_only_two_files(tmp_path):
    """Through the front door, with a missing cut and missing words."""
    sc = [Scene(k, "day", i) for i, k in enumerate(("hills", "city", "sea", "market"))]
    make_reel(tmp_path / "ref.mp4", [dict(scene=s, frames=20) for s in sc], size=(360, 640), texts=[caption("a", "GOOD MORNING", 5, 70, size=.05)])
    make_reel(tmp_path / "ours.mp4", [dict(scene=sc[0], frames=40), dict(scene=sc[2], frames=40)], size=(360, 640))
    from conftest import tool
    r = tool("review", tmp_path / "ref.mp4", tmp_path / "ours.mp4", projects=tmp_path)
    assert r["verdict"] == "fail" and any("cuts" in f for f in r["must_fix"]) and any("words" in f for f in r["must_fix"])
    assert cv2.imread(r["look_at"][0]) is not None
