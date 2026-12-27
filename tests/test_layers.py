"""Edits made of layers: reading them, drawing them, proving a reading by rebuilding, and filling them with somebody's clips.

The edits in examples/layered.py are drawn with plain OpenCV, so neither the reader nor the renderer is marking its own homework.
"""
import copy
import json
import os
import wave

import cv2
import layered
import numpy as np
import pytest
from conftest import tool

from rm_core import compose, grade, layers, layout, media, reading, rebuild, scene, sources
from rm_core.cli import ToolError
from rm_core.plan import read_json, write_json

READ = {}


def reading_of(name, folder):
    """Each synthetic edit is read once per worker."""
    if name not in READ:
        path = folder / f"{name}.mp4"
        truth = layered.write(path, name)
        plan, evidence, _ = reading.read(path)
        plan.update(schema=3, output={"width": truth["size"][0], "height": truth["size"][1], "fps": "30", "audio": "none"})
        scene.validate(plan)
        P = reading.Reel(path).part()
        masks = {k: {t: cv2.resize(m.astype(np.uint8), P.shape[2:0:-1]) > 0 for t, m in v.items()} for k, v in evidence["masks"].items()}
        READ[name] = plan, evidence, P, truth, masks
    return READ[name]


@pytest.mark.parametrize("name", layered.EDITS)
def test_reads_an_edit_it_has_no_name_for(name, tmp_path_factory):
    plan, _, P, truth, masks = reading_of(name, tmp_path_factory.mktemp("read"))
    got = layered.score(plan, truth)
    for what in ("cuts", "windows", "treated", "blends", "still"):
        assert got.get(what, 1) == 1, (what, got)
    report, _, _ = rebuild.compare(P, plan, masks)
    # Inside a dissolve neither picture is ever seen clean, so those frames cannot be proven either way: the exactly right answer explains .895 of this edit, and .98 of what can be checked.
    provable = report["seen_elsewhere"] if truth.get("blends") else 1
    assert report["understood"] > .93 * provable and provable > .9, report
    assert not any(q["kind"] == "group" and q.get("id") == "picture" for q in plan["scene"])  # no black bars were made up


def test_a_soft_change_is_timed_by_its_steep_part():
    """A moving camera carries the pictures on before and after a dissolve; how the video was compressed must not move the answer."""
    drift = np.r_[np.linspace(0, .06, 3), np.linspace(.06, .93, 11)[1:], np.linspace(.93, 1, 6)[1:]]
    noise = np.random.default_rng(0).normal(0, .006, len(drift))
    first, last = layout.bend(np.r_[0, (drift + noise)[1:-1], 1])
    assert abs(first - 2) <= 1 and abs(last - 12) <= 1
    assert layout.bend(np.linspace(0, 1, 12)) == (0, 11)  # nothing to trim


def test_rebuild_notices_what_is_wrong(tmp_path):
    plan, evidence, P, _, _ = reading_of("cards", tmp_path)
    good, _, _ = rebuild.compare(P, plan)
    assert good["understood"] > .98 and not rebuild.layered(P, plan, evidence["windows"])
    wide = copy.deepcopy(plan)
    for part in wide["parts"].values():
        for q in part:
            if "box" in q:
                q["box"][2] *= 1.15
    assert rebuild.compare(P, wide)[0]["understood"] < good["understood"] - .03
    # A recipe without the cards still shows every pixel "somewhere": the missing windows have to be named.
    flat = copy.deepcopy(plan)
    for part in flat["parts"].values():
        part[:] = [q for q in part if q["kind"] == "media"]
    assert rebuild.layered(P, flat, evidence["windows"])
    single = {**plan, "parts": {}, "slots": {"s1": {}}, "scene": [{"kind": "media", "slot": "s1"}]}
    assert rebuild.compare(P, single)[0]["changes_understood"] < good["changes_understood"] - .4


def recipe(scene_, slots, frames=30, size=(360, 640), **more):
    return {"schema": 3, "kind": "edit", "output": {"width": size[0], "height": size[1], "fps": "30", "audio": "none"}, "frames": frames, "scene": scene_, "slots": {s: {} for s in slots},
            "words": {}, "parts": {}, "graphs": {}, **more}


def close(a, b):
    return float(np.abs(a.astype(np.float32) - b).mean())


def test_draws_what_plain_opencv_draws():
    W, H = 360, 640
    a, b = layered.shot(1, 5, W, H), layered.shot(2, 5, W, H)
    pictures = sources.Pictures({"s1": [a], "s2": [b]})
    keys = {"keys": [[0, [.1, .2, .3, .3 * W / H]], [20, [.5, .5, .4, .4 * W / H]]]}
    plan = recipe([{"kind": "media", "slot": "s1"}, {"kind": "media", "slot": "s2", "mask": {"node": {"kind": "paint", "shape": "ellipse", "box": keys}}},
                   {"kind": "media", "slot": "s2", "box": [.5, 0, .5, .25], "span": [10, 30], "filters": [{"type": "invert", "by": 1}]}], ["s1", "s2"])
    scene.validate(plan)
    p = compose.Painter(plan, pictures)
    for t in (0, 9, 10, 20):
        u = min(t / 20, 1)
        x, y, w = .1 + .4 * u, .2 + .3 * u, .3 + .1 * u
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (int((x + w / 2) * W * 16 - 8), int((y * H + w * W / 2) * 16 - 8)), int(w * W / 2 * 16), 255, -1, cv2.LINE_AA, 4)
        want = b * (m[..., None] / 255) + a * (1 - m[..., None] / 255)
        if t >= 10:
            k = max(180 / W, 160 / H)
            small = cv2.resize(b, (180, round(H * k)), interpolation=cv2.INTER_AREA)
            top = (small.shape[0] - 160) // 2
            want[:160, 180:] = 255 - small[top:top + 160]
        assert close(p.frame(t), want) < 1.2, t


def test_layers_can_hold_each_other_and_repeat():
    pictures = sources.Pictures({"s1": [np.full((64, 36, 3), 200, np.uint8)], "s2": [np.full((64, 36, 3), 60, np.uint8)]})
    parts = {"one": [{"kind": "media", "slot": "s1"}, {"kind": "media", "slot": "s2", "box": [.5, .5, .5, .5]}], "two": [{"kind": "use", "part": "one"}, {"kind": "use", "part": "one", "box": [0, 0, .5, .5]}]}
    f = compose.Painter(recipe([{"kind": "use", "part": "two"}], ["s1", "s2"], parts=parts), pictures).frame(0)
    seen = [f[int(y * 640), int(x * 360), 0] for x, y in ((.1, .1), (.4, .4), (.9, .1), (.9, .9))]
    assert seen == [200, 60, 200, 60]


def test_a_broken_recipe_is_refused():
    fine = recipe([{"kind": "media", "slot": "s1"}], ["s1"])
    scene.validate(fine)
    for change in ({"scene": [{"kind": "media", "slot": "nobody"}]}, {"scene": [{"kind": "script", "code": "import os"}]}, {"scene": [{"kind": "media", "slot": "s1", "run": "rm"}]},
                   {"scene": [{"kind": "use", "part": "a"}], "parts": {"a": [{"kind": "use", "part": "a"}]}}, {"scene": [{"kind": "media", "slot": "s1", "span": [5, 5]}]},
                   {"scene": [{"kind": "media", "slot": "s1", "opacity": {"keys": [[3, 1], [1, 0]]}}]}, {"scene": [{"kind": "media", "slot": "s1", "box": [0, 0, float("nan"), 1]}]}):
        with pytest.raises(ToolError):
            scene.validate({**fine, **change})


def test_a_project_effect_is_data_and_never_code():
    steps = [{"id": "n", "op": "noise", "size": .1, "seed": 1}, {"id": "k", "op": "mul", "a": "n", "b": "v.by"}, {"id": "x2", "op": "add", "a": "x", "b": "k"}, {"id": "out", "op": "sample", "a": "picture", "x": "x2", "y": "y"}]
    plan = recipe([{"kind": "media", "slot": "s1", "filters": [{"type": "graph", "name": "melt", "values": {"by": .2}}]}], ["s1"], graphs={"melt": {"steps": steps}})
    scene.validate(plan)
    a = layered.shot(3, 0, 360, 640)
    p = sources.Pictures({"s1": [a]})
    f = compose.Painter(plan, p).frame(0)
    assert close(f, a) > 5 and np.array_equal(f, compose.Painter(plan, p).frame(0))
    for bad in ({"op": "eval", "a": 1}, {"op": "add", "a": "__import__", "b": 1}, {"op": "add", "a": "later", "b": 1}, {"op": "sample", "a": "/etc/passwd", "x": "x", "y": "y"}):
        with pytest.raises(ToolError):
            scene.validate({**plan, "graphs": {"melt": {"steps": [{"id": "s", **bad}]}}})


def test_heads_stay_in_the_window():
    wide = {"width": 3840, "height": 2160, "seen": [{"t": 0, "people": 1, "size": .8, "px": .7, "py": .55, "cut": False}]}
    option = {"in": 0, "face": False, "fx": .5, "fy": .5}
    for shape in (9 / 16, 1, 16 / 9, 3):
        x, y, tight, _ = layers.frame_up({}, shape, (600 * shape, 600), wide, option, 1)
        w, h = layers.crop_of(shape, wide, tight)
        top = min(max(y, h / 2), 1 - h / 2) - h / 2
        left = min(max(x, w / 2), 1 - w / 2) - w / 2
        assert top <= .15 + 1e-6 and left <= .7 <= left + w, shape


def test_colour_moves_like_toward_like_and_spares_skin():
    look = lambda lift, blue: [np.clip(np.dstack([np.full((200, 200), 190 + blue), np.full((200, 200), 150), np.full((200, 200), 90)]) + np.linspace(-60, 60, 200)[:, None, None] + lift, 0, 255).astype(np.uint8)]
    ours, theirs = grade.measure(look(0, 0)), grade.measure(look(-14, 30))
    lut = grade.transfer(ours, theirs)
    after = grade.measure([layers.apply(look(0, 0)[0], lut)])
    before, now = grade.alike(ours, theirs), grade.alike(after, theirs)
    assert abs(now["middle"]) < abs(before["middle"])
    assert np.isfinite(lut).all() and lut.min() >= 0 and lut.max() <= 1
    # Neutral in, neutral out, when both looks are the same.
    same = grade.transfer(ours, ours)
    from rm_core import color
    assert np.abs(same - color.grid()).mean() < .02
    grey = np.sort(layers.apply(np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2), lut).mean(2).ravel())
    assert (np.diff(layers.apply(np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2), lut).mean(2).ravel()) >= -1.01).all() and grey[-1] > 200


def tone(path, seconds=3.0, rate=48000, level=.05):
    t = np.arange(int(seconds * rate)) / rate
    y = (np.sin(2 * np.pi * 330 * t) * level * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes(y.tobytes())


def test_the_whole_way_from_reel_to_reel(example, tmp_path, monkeypatch):
    """Read a tile wall, fill it with clips, check it, change it, keep the style, use the style again. No step may need more than the tools say."""
    monkeypatch.setenv("REELMATCH_STYLES", str(tmp_path / "styles"))
    projects = tmp_path / "projects"
    ref = tmp_path / "SECRETNAME.mp4"
    layered.write(ref, "tiles")
    tool("analyze_reference", ref, "--project", "wall", projects=projects)
    read = tool("recipe", "--project", "wall", projects=projects)
    assert read["made_of_layers"] and any("pictures on screen" in s for s in read["built_from"]) and read["rebuild"]["understood"] > .93
    (projects / "wall" / "index.json").write_text((example["dir"] / "index.json").read_text())
    p = projects / "wall" / "reference" / "recipe.json"
    plan = read_json(p)
    plan["words"]["t1"] = {"text": "", "reference": "SECRET WORDS", "start": 10, "end": 60}
    plan["scene"].append({"kind": "text", "words": "t1", "size": .1, "box": [.2, .4, .6, .2], "span": [10, 60]})
    write_json(p, plan)
    made = tool("assemble", "--project", "wall", "--text", "t1=Our week", "--shape", "640x360", "--draft", projects=projects)
    assert made["made_of_layers"] and made["audio"] == "none" and media.probe(made["video"])["has_audio"] is False
    assert media.probe(made["video"])["width"] == 640 and made["account"]["copied"] and any("music" in s for s in made["account"]["not_copied"])
    checked = tool("check", "--project", "wall", projects=projects)
    assert checked["passed"], checked["problems"]
    assert checked["changes_like_the_reference"] > .8 and all(os.path.exists(f) for f in checked["look_at"])
    place = made["places"][0]["place"]
    tone(tmp_path / "song.wav")
    v2 = tool("edit", "--project", "wall", "--do", f"swap {place}", "--do", "text t1 words='Four days' size=x0.8", "--do", f"sound track file='{(tmp_path / 'song.wav').as_posix()}'", "--do", "cut 1.0 1.5", "--draft", projects=projects)
    info = media.probe(v2["video"])
    assert info["has_audio"] and abs(info["duration"] - (72 - 15) / 30) < .05 and any("mute" in w for w in v2["warnings"])
    level = layers.loudness(media.read_audio(v2["video"]), 48000)
    assert abs(level + 14) < 1.5
    v = read_json(projects / "wall" / "edits" / "v2" / "edit_plan.json")
    old = read_json(projects / "wall" / "edits" / "v1" / "edit_plan.json")
    assert v["slots"][place]["clip"] != old["slots"][place]["clip"] and v["words"]["t1"]["text"] == "Four days"
    # The style keeps how it is made and nothing of whose it was.
    kept = tool("recipe", "--project", "wall", "--save", "Tile wall", "--about", "a wall of small moments", projects=projects)
    said = open(kept["file"], encoding="utf-8").read()
    for word in ("SECRET", "Four days", "Our week", str(tmp_path), "clip\"", ".mp4", "song"):
        assert word not in said, word
    assert [s["name"] for s in tool("recipe", "--styles", projects=projects)["styles"]] == ["Tile wall"]
    again = tool("recipe", "--project", "next", "--style", "Tile wall", projects=projects)
    assert again["pictures"] == read["pictures"]
    (projects / "next" / "index.json").write_text((example["dir"] / "index.json").read_text())
    assert tool("assemble", "--project", "next", "--draft", "--shape", "360x640", projects=projects)["size"] == "360x640"
    bad = tool("recipe", "--project", "other", "--style", "../../etc/passwd", projects=projects, ok=False)
    assert "no saved style" in bad["error"]


def test_ordinary_reels_keep_the_ordinary_way(example):
    """A plain run of shots is read as one, and assembling it does not change."""
    read = tool("recipe", "--project", "demo", projects=example["projects"])
    assert read["made_of_layers"] is False
    p = example["dir"] / "reference" / "recipe.json"
    assert json.loads(p.read_text(encoding="utf-8"))["use"] is False
    p.unlink()  # other tests share this project


def test_sound_comes_only_when_asked(tmp_path):
    plan = recipe([{"kind": "media", "slot": "s1"}], ["s1"])
    from rm_core import layer_notes
    with pytest.raises(ToolError):
        layer_notes.sound(plan, "track", {})
    assert plan["output"]["audio"] in ("none", "track")
    tone(tmp_path / "s.wav", .6)
    plan["slots"]["s1"]["clip"] = {"path": "x", "in": 0}
    layer_notes.sound(plan, "track", {"file": str(tmp_path / "s.wav")})
    said = layers.soundtrack(plan, {}, tmp_path / "out.wav")
    assert "mute" in said[0]
    with wave.open(str(tmp_path / "out.wav")) as f:
        y = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2)
    assert len(y) == 48000 and np.abs(y[int(.62 * 48000):int(.8 * 48000)]).max() > 200 and np.abs(y).max() < 32000  # it rings out instead of stopping


def test_clips_are_not_repeated_while_others_are_free(example):
    index = read_json(example["dir"] / "index.json")
    slots = {f"s{i}": {"frames": 20} for i in range(1, 5)}
    plan = recipe([{"kind": "media", "slot": f"s{i}", "box": [(i - 1) % 2 / 2, (i - 1) // 2 / 2, .5, .5]} for i in range(1, 5)], slots, frames=20)
    layers.fill(plan, index["clips"])
    used = [s["clip"]["path"] for s in plan["slots"].values()]
    assert len(set(used)) == 4 and not any("bad_" in u for u in used)


def test_left_out_moments_are_never_used():
    from rm_core import cli, footage
    import index_clips
    n = 60
    tracks = {k: [.5] * n for k in ("quality", "energy", "face", "fx", "fy", "dx", "dy", "bright")} | {"scale": [1.0] * n, "cut": [False] * n}
    clip = {"name": "beach.mov", "tracks": tracks, "duration": n / footage.RATE}
    index_clips.leave_out([clip], ["beach:2-5"])
    w = footage.windows(clip, 1.0)
    assert len(w["start"]) and ((w["start"] + 1 <= 2.001) | (w["start"] >= 4.999)).all()
    index_clips.leave_out([clip], ["beach"])
    assert footage.windows(clip, 1.0) is None
    with pytest.raises(cli.ToolError):
        index_clips.leave_out([clip], ["mountain"])


def test_a_pane_in_the_corner_of_the_room_is_not_a_window():
    """It rests on two sides of the frame and moves only while the camera is being put down."""
    still = {t: (3, 0, 0, 90 - max(0, 12 - t), 40 - max(0, 12 - t)) for t in range(400)}
    assert layout._in_a_corner(still, 135, 240)
    slides = {t: (3, 0, 0, 10 + t, 40) for t in range(100)}
    assert not layout._in_a_corner(slides, 135, 240)
    free = {t: (3, 20, 20, 90 - max(0, 12 - t), 80) for t in range(400)}
    assert not layout._in_a_corner(free, 135, 240)


def test_no_hairline_between_neighbours():
    """Three tiles whose borders fall between pixels, over black: every pixel is fully covered."""
    third = 1 / 3
    tiles = [{"kind": "paint", "fill": "#ffffff", "box": [i * third, 0, third, 1]} for i in range(3)]
    f = compose.Painter(recipe(tiles, {}, size=(400, 640)), None).frame(0)
    assert f.min() == 255


def test_reads_a_window_before_a_soft_copy_and_leaning_cards_and_wipes():
    """Three things a cut detector cannot see: a still window over its own blur, a photograph lying at an angle, a circle that opens."""
    H, W, n = 480, 270, 40
    a, b, c = (lambda t, i=i: layered.shot(i, t, W, H) for i in (3, 5, 8))
    soft = []
    for t in range(n):
        f = cv2.GaussianBlur(a(t), (0, 0), 14)
        f[150:330, 24:246] = cv2.resize(a(t)[120:360], (222, 180), interpolation=cv2.INTER_AREA)
        soft.append(f)
    V = np.stack(soft)
    found = layout.insets(V, layout.hard(layout.changes(V)[0]))
    assert len(found) == 1 and found[0]["own"] and np.abs(np.subtract(found[0]["path"][20], (24, 150, 246, 330))).max() < 4

    M = cv2.getRotationMatrix2D((80, 100), -9, 1)
    M[:, 2] += (55, 110)
    cards = []
    for t in range(n):
        f = b(t)
        if t >= 12:
            card = np.full((200, 160, 3), 245, np.uint8)
            card[10:170, 10:150] = cv2.resize(c(t)[100:380], (140, 160), interpolation=cv2.INTER_AREA)
            on = cv2.warpAffine(np.full((200, 160), 255, np.uint8), M, (W, H)) > 127
            f = np.where(on[..., None], cv2.warpAffine(card, M, (W, H)), f)
        cards.append(f)
    V = np.stack(cards)
    found = layout.leaning(V, layout.hard(layout.changes(V)[0]))
    assert len(found) == 1 and abs(found[0]["start"] - 12) <= 2 and abs(found[0]["turn"] - 9) < 1.5 and found[0]["end"] == n

    ys, xs = np.mgrid[0:H, 0:W]
    d = np.hypot(xs - W / 2, ys - H / 2)
    V = np.stack([np.where((d < (t - 14) * 22)[..., None], c(t), a(t)) for t in range(n)])
    R = layout.changes(V)[0]
    (first, last, kind, where, reach), = layout.wipes(V, R, layout.hard(R))
    assert kind == "circle" and abs(first - 15) <= 2 and abs(last - 27) <= 3 and np.hypot(where[0] - W / 2, where[1] - H / 2) < 36  # centres are tried an eighth of the frame apart
    assert not layout.insets(V, layout.hard(R)) and not layout.leaning(V, layout.hard(R))


def test_a_picture_shrunk_to_nothing_still_renders():
    """Its shape at that size is meaningless, and once divided by zero."""
    plan = recipe([{"kind": "media", "slot": "s1", "box": {"keys": [[0, [0, 0, 1, 1]], [29, [.5, 0, 0, 1]]]}}], ["s1"])
    assert min(sources.survey(plan)["s1"]["shapes"]) > 0
