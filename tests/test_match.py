"""Indexing, assembling, grading and checking."""
import re
import shutil

import cv2
import numpy as np
import pytest
from conftest import tool
from synth import Scene, make_clip

import check
from rm_core import color, footage, media, render
from rm_core.plan import read_json, write_json


def ffmpeg_cuts(path, floor=.12):
    """Cut frames by ffmpeg's own scene score: a second opinion, independent of our detector."""
    log = media.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=270:-2,select='gte(scene,0)',metadata=print:file=-", "-f", "null", "-"]).decode()
    s = np.array([float(x) for x in re.findall(r"scene_score=([\d.]+)", log)])
    return s, [i for i in range(1, len(s) - 1) if s[i] > floor and s[i] >= s[max(0, i - 3):i + 4].max()]


def test_index_prefers_good_footage(example):
    q = {c["file"]: c["best_quality"] for c in example["index"]["clips"]}
    assert len(q) == 10 and not example["index"]["skipped"]
    worst_good = min(v for k, v in q.items() if not k.startswith("bad_"))
    assert worst_good > 1.5 * max(v for k, v in q.items() if k.startswith("bad_"))


def test_index_reads_awkward_files(example):
    c = {x["name"]: x for x in read_json(example["dir"] / "index.json")["clips"]}
    side = c["phone_sideways.mp4"]
    assert side["rotation"] in (90, 270) and (side["width"], side["height"]) == (540, 960) and side["fps"] == "30000/1001"
    f = next(media.read_frames(side, 54, 96, 5)).astype(float)
    assert f[:8].std((0, 1)).max() < 12 < f[:, :8].std((0, 1)).max()  # even sky along the top, not down one side
    assert c["hdr_evening.mp4"]["hdr"] == "hlg"
    assert {x["fps"] for x in c.values()} >= {"24", "25", "30", "50", "60"}


def test_moments_never_span_a_cut_inside_a_clip(tmp_path):
    a = make_clip(tmp_path / "a.mp4", Scene("hills", "day", 1), 2, (270, 480), "30")
    b = make_clip(tmp_path / "b.mp4", Scene("city", "night", 2), 2, (270, 480), "30")
    media.run(["ffmpeg", "-v", "error", "-i", a, "-i", b, "-filter_complex", "[0][1]concat=n=2", tmp_path / "ab.mp4"])
    info = media.probe(tmp_path / "ab.mp4")
    clip = {**info, "tracks": footage.measure(info, contents=False)[0]}
    starts = footage.windows(clip, 1.0)["start"]
    assert len(starts) and not [s for s in starts if s < 1.8 and s + 1.0 > 2.2]


def test_output_matches_reference(example):
    video = example["made"]["video"]
    info = media.probe(video)
    assert (info["width"], info["height"], info["fps"]) == (1080, 1920, "30")
    streams = media.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", video]).decode().split()
    assert streams == ["video"]  # no music track, no audio at all
    tags = media.run(["ffprobe", "-v", "error", "-show_entries", "stream=color_space,color_transfer,color_primaries", "-of", "csv=p=0", video])
    assert tags.decode().strip().split(",") == ["bt709"] * 3  # or phones and apps may shift the colours
    score, found = ffmpeg_cuts(video)
    assert len(score) == 240
    # The dissolve has no single jump for ffmpeg to see, and a flash or whip smears it, so those are left to check.py below.
    for cut in (48, 96, 204):
        assert min(abs(cut - f) for f in found) <= 1, (cut, found)


def test_spoiled_clips_are_not_used_and_moments_do_not_repeat(example):
    shots = read_json(example["dir"] / "edits" / "v1" / "edit_plan.json")["shots"]
    assert not [s for s in shots if "bad_" in s["clip"]["path"]]
    spans = {}
    for s in shots:
        spans.setdefault(s["clip"]["path"], []).append((s["clip"]["in"], s["clip"]["in"] + s["duration"]))
    for v in spans.values():
        v.sort()
        assert all(a[1] <= b[0] + 1e-6 for a, b in zip(v, v[1:]))


def test_check_passes_and_measures(example):
    r = tool("check", "--project", "demo", projects=example["projects"])
    assert r["passed"], r["problems"]
    assert r["shots"] == {"reference": 7, "ours": 7} and r["worst_cut_frames_off_reference"] <= 1 and r["cuts_seen"] == "6 of 6"
    for t in r["texts"]:
        assert t["readable"] and abs(t["start_frames_off_plan"]) <= 1 and abs(t["end_frames_off_plan"]) <= 1
    sheet = cv2.imread(r["look_at"][0])
    assert sheet is not None and sheet.std() > 20
    assert media.probe(r["side_by_side_video"])["duration"] == pytest.approx(8, abs=.05)


def test_check_catches_a_wrong_edit(small, tmp_path):
    """If the video does not do what the plan says, check must notice."""
    d = small.version_dir(1)
    plan = read_json(d / "edit_plan.json")
    render.render_version(small, 1, plan, draft=True)
    plan["shots"][0]["end_frame"] = plan["shots"][1]["start_frame"] = 45  # the file still cuts at 48
    r = check.compare(plan, small.load(1), d / "reel.mp4", False, tmp_path)
    assert not r["passed"] and "shot 2" in r["problems"][0]
    plan["output"]["width"] = 1080
    assert any("Size" in p for p in check.compare(plan, small.load(1), d / "reel.mp4", False, tmp_path)["problems"])


def test_grade_moves_clips_toward_one_look(example):
    plan = read_json(example["dir"] / "edits" / "v1" / "edit_plan.json")
    target = plan["look"]
    before, after = [], []
    for s in plan["shots"]:
        frames = list(media.read_frames(media.probe(s["clip"]["path"]), 54, 96, 4, start=s["clip"]["in"], count=3))
        src = color.look(frames)
        lut = color.match_lut(src, target, .7).reshape(33, 33, 33, 3)
        idx = [np.round(f[..., ::-1].astype(float) / 255 * 32).astype(int) for f in frames]
        graded = [(lut[i[..., 2], i[..., 1], i[..., 0]][..., ::-1] * 255).astype(np.uint8) for i in idx]
        before.append(src), after.append(color.look(graded))
    dist = lambda looks: np.mean([color.distance(x, target) for x in looks])
    assert dist(after) < .8 * dist(before)
    means = lambda looks: np.std([x["lab_mean"] for x in looks], axis=0).sum()
    assert means(after) < means(before)  # and the clips sit closer to each other


def test_neutral_grade_changes_nothing():
    same = {"lab_mean": [50, 0, 0], "lab_std": [20, 10, 10]}
    assert np.abs(color.match_lut(same, same, 1.0) - color.grid()).max() < .01


def test_hdr_tone_curve():
    for kind, white in (("pq", .58), ("hlg", .75)):  # signal level of 203-nit reference white
        out = color.hdr_lut(kind, 101).reshape(101, 101, 101, 3)
        grey = np.array([out[i, i, i, 0] for i in range(101)])
        assert (np.diff(grey) >= -1e-6).all() and grey[0] < .01
        assert .88 < grey[round(white * 100)] < .98


def test_clip_sound_only_when_asked(small):
    plan = small.load(1)
    plan["output"]["audio"] = "clips"
    out = small.dir / "s.mp4"
    render.render(plan, out, small.dir / "w", draft=True)
    info = media.probe(out)
    assert info["has_audio"]
    y = media.read_audio(out)
    street = next(s for s in plan["shots"] if "camera_street" in s["clip"]["path"])  # the only clip with sound
    a, b = (int(street[k] * 48000) for k in ("start", "end"))
    assert np.abs(y[a + 5000:b - 5000]).max() > .05
    quiet = next(s for s in plan["shots"] if "camera_street" not in s["clip"]["path"] and s["id"] not in (street["id"] - 1, street["id"] + 1))
    assert np.abs(y[int(quiet["start"] * 48000) + 5000:int(quiet["end"] * 48000) - 5000]).max() < .01


def test_not_enough_footage_warns_or_stops(example, tmp_path):
    from assemble import build
    pattern = read_json(example["dir"] / "reference" / "edit_plan.json")
    index = read_json(example["dir"] / "index.json")
    one = {"clips": [c for c in index["clips"] if c["name"] == "phone_ridge.mp4"]}
    _, warnings = build(pattern, one)
    assert any("reuses" in w for w in warnings)


def test_forget_leaves_own_references_alone(small):
    r = tool("fetch_reference", "--forget", "--project", "demo", projects=small.dir.parent, ok=False)
    assert "did not come from a link" in r["error"] and (small.reference / "proxy.mp4").exists()
    p = read_json(small.pattern)
    p["reference"]["from_link"] = True
    write_json(small.pattern, p)
    tool("fetch_reference", "--forget", "--project", "demo", projects=small.dir.parent)
    assert not (small.reference / "proxy.mp4").exists() and (small.version_dir(1) / "reel.mp4").exists()


def test_source_is_deleted_only_when_told(example, tmp_path):
    src = tmp_path / "linked.mp4"
    shutil.copy(example["base"] / "reference.mp4", src)
    tool("analyze_reference", src, "--project", "l", "--no-ocr", "--delete-source", projects=tmp_path)
    assert not src.exists() and (example["base"] / "reference.mp4").exists()


def test_text_the_fonts_cannot_draw_is_reported():
    from rm_core import text
    assert text.undrawable({"text": "Café नमस्ते 100%"}) == []
    assert text.undrawable({"text": "sun \N{SUN WITH FACE}"}) == ["\N{SUN WITH FACE}"]


def test_a_faint_cut_in_a_burst_does_not_shift_the_rest():
    pairs, extra = check.match_cuts([264, 267, 270, 273, 276], [264, 267, 273, 276], 4)
    assert pairs == [(264, 264), (267, 267), (270, None), (273, 273), (276, 276)] and not extra


def test_a_warm_reel_does_not_turn_a_blue_sea_grey():
    """Colours get bolder in their own hue; they are not pulled to the reel's average tint. Skin moves least."""
    reel = {"lab_mean": [50.35, 2.58, 10.03], "lab_std": [25.75, 15.3, 22.48]}
    def after(rgb):
        scene = np.repeat(np.linspace(30, 225, 256).astype(np.uint8).reshape(16, 16, 1), 3, 2)  # mostly grey, as a dull day is
        scene[:5] = rgb[::-1]
        look = color.look([scene])
        lut = color.match_lut(look, reel, .7)
        at = lut[np.abs(color.grid() - np.float32(rgb) / 255).sum(1).argmin()]
        near = color.grid()[np.abs(color.grid() - np.float32(rgb) / 255).sum(1).argmin()]
        lab = [color.lab(np.uint8([[np.round(x[::-1] * 255)]]))[0, 0] for x in (near, at)]
        return [float(np.hypot(*x[1:])) for x in lab], [float(np.degrees(np.arctan2(x[2], x[1]))) for x in lab]
    (sea, bolder), (hue, now) = after((60, 120, 150))
    assert bolder > sea * 1.15 and abs(hue - now) < 12
    (skin, moved), (hue, now) = after((205, 160, 135))
    assert moved < skin * 1.25 and abs(hue - now) < 8
