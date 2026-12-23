"""Reference analysis against synthetic media whose truth is known."""
from fractions import Fraction

import numpy as np
import pytest
from conftest import tool
from synth import Scene, caption, click_track, make_reel

import analyze_reference
from rm_core import audio, media

SOURCES = ["testsrc2", "smptebars", "mandelbrot=start_scale=2", "rgbtestsrc", "testsrc", "smptehdbars"]


def lavfi_reel(path, frames, rate, size="270x480"):
    args, chain = [], ""
    for i, n in enumerate(frames):
        src = SOURCES[i % len(SOURCES)]
        args += ["-f", "lavfi", "-i", f"{src}{':' if '=' in src else '='}s={size}:r={rate}"]
        chain += f"[{i}]trim=end_frame={n},setsar=1,format=yuv420p[v{i}];"
    chain += "".join(f"[v{i}]" for i in range(len(frames))) + f"concat=n={len(frames)}[v]"
    media.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", chain, "-map", "[v]", "-c:v", "libx264", path])
    return list(np.cumsum(frames)[:-1])


def analysed(src, tmp_path, **kw):
    proxy = tmp_path / "proxy.mp4"
    media.make_proxy(media.probe(src), proxy, 270)
    return analyze_reference.analyse(proxy, want_text=False, **kw)[0]


def cuts(plan):
    return [s["start_frame"] for s in plan["shots"][1:]]


@pytest.mark.parametrize("rate,frames", [("30", [45, 20, 10, 6, 33, 26]), ("30000/1001", [31, 17, 40, 12]), ("24", [24, 9, 30, 15]), ("60", [50, 21, 64])])
def test_cuts_within_one_frame(tmp_path, rate, frames):
    truth = lavfi_reel(tmp_path / "ref.mp4", frames, rate)
    plan = analysed(tmp_path / "ref.mp4", tmp_path)
    assert Fraction(plan["output"]["fps"]) == Fraction(rate)
    found = cuts(plan)
    assert len(found) == len(truth), (found, truth)
    assert max(abs(a - b) for a, b in zip(found, truth)) <= 1
    assert plan["shots"][-1]["end_frame"] == sum(frames)


def test_movement_and_captions_are_not_cuts(tmp_path):
    s = Scene("city", "day", 3)
    make_reel(tmp_path / "ref.mp4", [dict(scene=s, frames=90, pan=(1.2, 0), zoom=(1, 1.3))], size=(270, 480),
              texts=[caption("a", "HELLO", 20, 40, size=.12), caption("b", "WORLD", 40, 60, size=.12)])
    assert cuts(analysed(tmp_path / "ref.mp4", tmp_path)) == []


@pytest.mark.parametrize("kind,length,reach", [("whip", 8, 1), ("dissolve", 12, 1), ("flash", 6, 1), ("zoom", 10, 1), ("fade_black", 12, 1)])
def test_transition_types(tmp_path, kind, length, reach):
    a, b = Scene("hills", "sunset", 11), Scene("city", "day", 12)
    truth = make_reel(tmp_path / "ref.mp4", [dict(scene=a, frames=40), dict(scene=b, frames=40, enter=(kind, length))], size=(270, 480))
    plan = analysed(tmp_path / "ref.mp4", tmp_path)
    assert len(cuts(plan)) == 1 and abs(cuts(plan)[0] - truth[0]) <= reach
    assert plan["shots"][1]["transition_in"]["type"] == kind


def test_camera_moves(tmp_path):
    s = Scene("city", "day", 5)
    make_reel(tmp_path / "ref.mp4", [dict(scene=s, frames=45, zoom=(1, 1.15)), dict(scene=Scene("hills", "day", 6), frames=45, pan=(.5, 0)),
                                     dict(scene=Scene("market", "dawn", 7), frames=45)], size=(270, 480))
    m = [x["motion"] for x in analysed(tmp_path / "ref.mp4", tmp_path)["shots"]]
    assert [x["label"] for x in m] == ["push_in", "pan_right", "static"]
    assert m[0]["zoom"] == pytest.approx(1.15, abs=.03)


@pytest.mark.parametrize("bpm", [84, 100, 120, 128, 150])
def test_tempo_within_two_bpm(tmp_path, bpm):
    click_track(tmp_path / "c.wav", bpm, 10, offset=.1)
    r = audio.beats(tmp_path / "c.wav", 10)
    assert r["tempo_bpm"] == pytest.approx(bpm, abs=2)
    off = [((t - .1) * bpm / 60 + .5) % 1 - .5 for t in r["beats"]]
    assert np.median(np.abs(off)) * 60 / bpm < 1 / 30  # beats sit within a frame


def test_silence_has_no_beat(tmp_path):
    media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=4", tmp_path / "s.wav"])
    assert audio.beats(tmp_path / "s.wav", 4)["beats"] == []


def test_cut_to_black_then_fade_in(tmp_path):
    """The dark stretch must not swallow a real cut just before it."""
    a, b, c = Scene("hills", "sunset", 11), Scene("city", "day", 12), Scene("sea", "dawn", 13)
    with media.Writer(tmp_path / "ref.mp4", 270, 480, "30") as out:
        for k in range(110):
            f = (a if k < 40 else b if k < 54 else c).frame(.5, 270, 480, t=k / 30)
            out.write((f * (1 if k < 54 else max(0, min(1, (k - 64) / 12)))).astype(np.uint8))
    plan = analysed(tmp_path / "ref.mp4", tmp_path)
    assert len(cuts(plan)) == 2 and abs(cuts(plan)[0] - 40) <= 1 and 54 <= cuts(plan)[1] <= 66
    assert [s["transition_in"]["type"] for s in plan["shots"]] == ["cut", "cut", "fade_black"]


def test_cut_inside_fast_action(tmp_path):
    a, b = Scene("city", "day", 14), Scene("market", "day", 15)
    truth = make_reel(tmp_path / "ref.mp4", [dict(scene=a, frames=24, pan=(1.3, 0)), dict(scene=b, frames=24, pan=(-1.3, 0))], size=(270, 480))
    assert cuts(analysed(tmp_path / "ref.mp4", tmp_path)) == truth


def test_correct_a_cut_by_hand(small):
    r = tool("analyze_reference", "--project", "demo", "--remove-cut", 2.4, "--add-cut", 7.4, projects=small.dir.parent)
    assert [round(s["start"] * 30) for s in r["shots"]] == [0, 48, 96, 132, 168, 204, 222]
    assert len(r["texts"]) == 3 and r["tempo_bpm"]
    tool("analyze_reference", "--project", "demo", "--remove-cut", 1.0, projects=small.dir.parent, ok=False)


def test_example_pattern(example):
    """Through the command line: cuts, tempo and text of the example reference."""
    a = example["analysis"]
    got = [round(s["start"] * 30) for s in a["shots"][1:]]
    assert len(got) == len(example["truth"]) and max(abs(x - y) for x, y in zip(got, example["truth"])) <= 1
    assert a["tempo_bpm"] == pytest.approx(150, abs=2)
    truth = [("Golden hour club", 6, 72, .28, .046), ("no plans\njust roads", 98, 160, .7, .036), ("SEE YOU THERE", 206, 238, .2, .036)]
    assert len(a["texts"]) == 3
    for t, (words, start, end, y, size) in zip(a["texts"], truth):
        assert "".join(t["reference_text"].lower().split()) == "".join(words.lower().split())
        assert abs(t["start"] * 30 - start) <= 1.01 and abs(t["end"] * 30 - end) <= 1.01
        assert t["y"] == pytest.approx(y, abs=.01) and t["size"] == pytest.approx(size, rel=.12)
    assert a["texts"][2]["box"] and not a["texts"][0]["box"]
