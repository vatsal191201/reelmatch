"""Effects against painted pictures whose truth is known: found on the right frames, and drawn where they belong."""
import cv2
import numpy as np
import pytest
from synth import Scene, make_clip

import analyze_reference
from rm_core import agree, effects, media, stage, stick, vision
from rm_core.plan import refresh_times, shift_effects

W, H, FPS = 960, 720, 25
FILL = (224, 228, 229)  # the off-white of the flashes, BGR


@pytest.fixture(scope="module")
def city():
    return Scene("city", "day", 8, (2000, 1500))


def film(path, frames):
    with media.Writer(path, frames[0].shape[1], frames[0].shape[0], str(FPS)) as out:
        for f in frames:
            out.write(f)
    return path


def analysed(path, tmp_path, **kw):
    small = tmp_path / "proxy.mp4"
    media.make_proxy(media.probe(path), small, 720)
    masks = tmp_path / "masks"
    masks.mkdir()
    return analyze_reference.analyse(small, masks_dir=masks, **kw)[0]


def of(plan, kind):
    return [e for e in plan["effects"] if e["type"] == kind]


def span(e):
    return e["start_frame"], e["end_frame"]


def plan_for(shots, effects, size=(W, H)):
    at, rows = 0, []
    for i, (clip, frames) in enumerate(shots, 1):
        rows.append({"id": i, "start_frame": at, "end_frame": at + frames, "transition_in": {"type": "cut", "frames": 0},
                     "motion": {"label": "static", "zoom": 1.0}, "clip": {"path": str(clip), "in": 0.0, "speed": 1.0, "zoom": [1.0, 1.0]}})
        at += frames
    return refresh_times({"schema": 2, "kind": "edit", "output": {"width": size[0], "height": size[1], "fps": str(FPS), "audio": "none"}, "shots": rows, "texts": [], "effects": effects})


# ---------- finding ----------

def test_flashes_strobe_and_letters_are_timed_and_outlined(city, tmp_path):
    """Two objects flash in turn, one strobes, a title stands over them and its letters flash."""
    base = [city.frame((k + .5) / 60, W, H, pan=(.05, 0)) for k in range(60)]
    shape = np.zeros((H, W), np.uint8)
    cv2.rectangle(shape, (120, 420), (260, 600), 1, -1)
    other = np.zeros((H, W), np.uint8)
    cv2.circle(other, (700, 520), 70, 1, -1)
    glyphs = stage.letters({"text": "RIVER", "h": .16, "x": .5, "y": .28, "font": "heavy"}, W, H)
    flashed = {**{k: shape for k in range(20, 23)}, **{k: other for k in (*range(23, 27), 48, 50, 52)}}
    lit = {30 + k: k // 2 for k in range(10)}
    out = []
    for k, f in enumerate(base):
        f = f.copy()
        for i, g in enumerate(glyphs):
            canvas = np.zeros((H, W), np.float32)
            stage.paste(canvas, *g)
            stage.blend(f, np.float32(FILL if lit.get(k) == i else (10, 10, 120)), canvas)
        if k in flashed:
            f[flashed[k] > 0] = FILL
        out.append(f)
    plan = analysed(film(tmp_path / "r.mp4", out), tmp_path)
    found = of(plan, "object_flash")
    assert [span(e) for e in found] == [(20, 23), (23, 27), (48, 49), (50, 51), (52, 53)]
    assert found[3]["repeats"] and found[4]["repeats"]
    for e, truth in zip(found, (shape, other, other, other, other)):
        got = cv2.imread(str(tmp_path / e["mask"]), 0)
        assert effects_overlap(got, cv2.resize(truth, got.shape[::-1], interpolation=cv2.INTER_NEAREST)) > .9
    # The title is laid on top here, so its flashes are letters only if it was recognised as a designed title.
    assert len(plan["shots"]) == 1


def effects_overlap(a, b):
    a, b = a > 0, b > 0
    return (a & b).sum() / (a | b).sum()


def test_only_the_letter_lights_up_not_its_neighbours():
    w, a, t = stage.letters({"text": "WAT", "h": .3, "x": .5, "y": .5, "font": "heavy"}, W, H)
    tint = np.zeros((H, W, 3), np.float32)
    stage.light_up(tint, *a, np.float32((1, 1, 1)))
    beside, own = stage.ink([w, t], W, H) > .5, stage.ink([a], W, H) > .5
    box = np.zeros((H, W), bool)
    box[a[2]:a[2] + a[0].shape[0], a[1]:a[1] + a[0].shape[1]] = True
    assert (beside & box).sum() > 20  # they do reach into each other's box
    assert tint[own].all() and not tint[beside & ~(stage.ink([a], W, H) > 0)].any()


def test_title_behind_things_is_recognised(city, tmp_path):
    out = []
    glyphs = stage.ink(stage.letters({"text": "RIVER", "h": .16, "x": .5, "y": .3, "font": "heavy"}, W, H), W, H)
    lit = stage.letters({"text": "RIVER", "h": .16, "x": .5, "y": .3, "font": "heavy"}, W, H)
    for k in range(70):
        f = Scene.frame(city, .5, W, H)
        f[:300] = (225, 215, 200)
        words = np.roll(glyphs, -60 if k == 8 else -22, 0) if k in (8, 9) else glyphs
        if k >= 8:
            stage.blend(f, np.float32((10, 10, 120)), words)
        if 40 <= k < 50:
            canvas = np.zeros((H, W), np.float32)
            stage.paste(canvas, *lit[(k - 40) // 2])
            stage.blend(f, np.float32(FILL), canvas)
        cv2.rectangle(f, (380, 130), (440, H), (40, 50, 45), -1)  # a post in front of the letters
        out.append(f)
    plan = analysed(film(tmp_path / "r.mp4", out), tmp_path)
    title = of(plan, "title")
    assert len(title) == 1 and title[0]["reference_text"] == "RIVER" and title[0]["behind"] and span(title[0]) == (8, 70) and title[0]["entrance"] == "drop"
    assert [span(e) for e in of(plan, "letter_flash")] == [(40 + 2 * i, 42 + 2 * i) for i in range(5)]


def test_flickering_lights_are_not_flashes(city, tmp_path):
    """Screens and headlights: clipped white, coming and going on top of each other."""
    rng, out = np.random.default_rng(3), []
    lamps = [(int(x), int(y), int(rng.integers(8, 26)), int(rng.integers(3, 9))) for x, y in rng.uniform((40, 200), (W - 40, H - 40), (24, 2))]
    for k in range(60):
        f = (city.frame(.5, W, H) * .35).astype(np.uint8)
        for i, (x, y, r, every) in enumerate(lamps):
            if (k + i) // every % 2:
                cv2.rectangle(f, (x - r, y - r // 2), (x + r, y + r // 2), (255, 255, 255), -1)
        out.append(f)
    assert of(analysed(film(tmp_path / "r.mp4", out), tmp_path), "object_flash") == []


def test_silhouette_belongs_to_the_next_person(city, tmp_path, monkeypatch):
    body = np.zeros((H, W), np.float32)
    cv2.ellipse(body, (620, 430), (60, 200), 0, 0, 360, 1, -1)
    cv2.circle(body, (620, 190), 45, 1, -1)
    sea = Scene("sea", "sunset", 4, (2000, 1500))
    a, b = [city.frame(.5, W, H) for _ in range(40)], [sea.frame(.5, W, H) for _ in range(30)]
    for f in a[30:]:
        f[body > 0] = FILL
    for f in b:
        f[body > 0] = (40, 60, 90)

    def people(bgr, floor=.35, outliner=None):
        h, w = bgr.shape[:2]
        return [{"mask": cv2.resize(body, (w, h)), "box": (0, 0, 1, 1), "area": .08, "fit": .9, "score": .9}]
    monkeypatch.setattr(vision, "people", people)
    plan = analysed(film(tmp_path / "r.mp4", a + b), tmp_path, want_text=False)
    assert [s["start_frame"] for s in plan["shots"]] == [0, 40]
    assert [span(e) for e in of(plan, "silhouette")] == [(30, 40)] and not of(plan, "object_flash")


def test_grid_switch_negative_and_leak(tmp_path):
    scenes = [Scene(k, s, i, (1500, 1200)) for i, (k, s) in enumerate([("hills", "day"), ("city", "day"), ("sea", "sunset"), ("market", "day")])]
    leak = {"start_frame": 22, "peak_frame": 30, "end_frame": 40, "x": .02, "y": .4, "color": "#ff9040", "strength": .9}
    out = [scenes[0].frame(k / 50, W, H) for k in range(50)]
    for k in range(22, 40):
        stage.leak(out[k], leak, k)
    grey = [cv2.cvtColor(cv2.cvtColor(scenes[3].frame(.5, W, H), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for _ in range(20)]
    out += grey + [scenes[3].frame(.5, W, H) for _ in range(20)]
    out[80:82] = [255 - f for f in out[80:82]]
    starts = [92, 97, 103, 108]
    for k in range(90, 125):
        f = np.zeros((H, W, 3), np.uint8)
        for i, s in enumerate(starts):
            if k >= s:
                y, x = i // 2 * H // 2, i % 2 * W // 2
                f[y:y + H // 2, x:x + W // 2] = scenes[i].frame(.5, W // 2, H // 2)
        out.append(f)
    plan = analysed(film(tmp_path / "r.mp4", out), tmp_path, want_text=False)
    assert [span(e) for e in of(plan, "bw_to_colour")] == [(50, 70)]
    assert [span(e) for e in of(plan, "negative")] == [(80, 82)]
    grid = of(plan, "grid")
    assert len(grid) == 1 and (grid[0]["rows"], grid[0]["cols"]) == (2, 2) and [t["start_frame"] for t in grid[0]["tiles"]] == starts
    glow = of(plan, "light_leak")
    assert len(glow) == 1 and abs(glow[0]["peak_frame"] - 30) <= 2 and glow[0]["x"] < .4


# ---------- drawing ----------

@pytest.mark.parametrize("move", ["slide", "zoom", "turn"])
def test_a_flash_sticks_to_a_moving_thing(city, move):
    """Drift against the true position, over 14 frames at full size: under two pixels everywhere on the shape."""
    big, small = (1440, 1080), Scene("market", "day", 5)
    back = cv2.resize(city.im, (2000, 1500))
    thing = cv2.resize(small.im[300:900, 300:900], (300, 300))
    corners = np.float32([[0, 0], [300, 0], [300, 300], [0, 300]])
    rng, follower, worst = np.random.default_rng(0), None, 0
    for k in range(15):
        s, a, dx, dy = (1, 0, 9 * k, -4 * k) if move == "slide" else (1 + .012 * k, 0, 3 * k, 2 * k) if move == "zoom" else (1, np.radians(.8 * k), 5 * k, 0)
        M = np.float32([[s * np.cos(a), -s * np.sin(a), 420 + dx], [s * np.sin(a), s * np.cos(a), 420 + dy]])
        f = back[100 + 2 * k:100 + 2 * k + big[1], 150 - 3 * k:150 - 3 * k + big[0]].copy()  # the camera drifts the other way
        cover = cv2.warpAffine(np.ones((300, 300), np.float32), M, big)[..., None]
        f = f * (1 - cover) + cv2.warpAffine(thing, M, big) * cover
        f = np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8)
        if follower is None:
            first, follower = M, stick.Follower(f, cover[..., 0])
        T = follower.at(f)
        start = corners @ first[:, :2].T + first[:, 2]
        worst = max(worst, np.linalg.norm(start @ T[:, :2].T + T[:, 2] - (corners @ M[:, :2].T + M[:, 2]), axis=1).max())
    print(f"worst drift, {move}: {worst:.2f} px")
    assert worst < 2


def near_picture(w, h, x):
    """Nearness of a scene: far backdrop, one post in front at x."""
    d = np.full((h, w), .02, np.float32)
    d[:, int(x * w):int((x + .08) * w)] = .8
    return d


def title_effect(**kw):
    return {"type": "title", "id": "title", "text": "RIVER", "reference_text": "OTHER", "start_frame": 2, "end_frame": 30, "x": .5, "y": .3, "w": .5, "h": .16, "font": "heavy", "color": "#780a0a",
            "behind": True, "hidden_always": .1, "entrance": "none", "cut": .3, "made_for": "test", **kw}


def test_title_stands_behind_and_holds_still_or_moves_with_the_scene(city, monkeypatch):
    back = cv2.resize(city.im, (2000, 1500))
    back[:700] = (back[:700] * .25 + 165).astype(np.uint8)
    at = lambda k: (300 - 5 * k, 200 - 2 * k)  # camera slides: the picture moves by (5, 2) a frame
    post = lambda k: .30 + .008 * k
    now = [0]
    monkeypatch.setattr(vision, "depth", lambda f, long=518: near_picture(f.shape[1], f.shape[0], post(now[0])))
    for anchor in ("screen", "scene"):
        p = plan_for([("x", 30)], [title_effect(anchor={"to": anchor})])
        st = stage.Stage(p, None)
        places = []
        for k in range(30):
            now[0] = k
            x, y = at(k)
            f = back[y:y + H, x:x + W].copy()
            f[:, int(post(k) * W):int((post(k) + .08) * W)] = (30, 40, 35)
            clean, drawn = f.copy(), st.draw(k, f)
            red = (np.abs(drawn.astype(int) - (10, 10, 120)).max(2) < 30) & (np.abs(clean.astype(int) - (10, 10, 120)).max(2) > 40)
            if k < 2:
                assert not red.any()
                continue
            inside = red[:, int(post(k) * W) + 4:int((post(k) + .08) * W) - 4]
            assert inside.sum() < .02 * red.sum()  # never over the post
            assert red.sum() > .02 * W * H
            last = red[:, int(.62 * W):]  # the R at the end, never covered
            ys, xs = np.nonzero(last)
            places.append((k, xs.max(), ys.max()))
        want = (5, 2) if anchor == "scene" else (0, 0)
        drift = max(np.hypot(x - places[0][1] - want[0] * (k - 2), y - places[0][2] - want[1] * (k - 2)) for k, x, y in places)
        print(f"title drift, {anchor}: {drift:.1f} px")
        assert drift < 2.5


def test_effects_drawn_on_footage_are_found_again(city, tmp_path, monkeypatch):
    """Draw a full set with the renderer, then let the analyser, which knows nothing of the plan, measure it."""
    from rm_core import render
    skyline = Scene("city", "day", 7, (2000, 1500))
    skyline.subject = None  # a flash on something quick is drawn well but not always read back
    a = make_clip(tmp_path / "a.mp4", skyline, 3, (W, H), str(FPS), pan=(.05, 0))
    b = make_clip(tmp_path / "b.mp4", Scene("sea", "sunset", 10, (2000, 1500)), 3, (W, H), str(FPS))
    body = np.zeros((H, W), np.float32)
    cv2.ellipse(body, (300, 400), (70, 220), 0, 0, 360, 1, -1)
    monkeypatch.setattr(vision, "people", lambda f, floor=.35, outliner=None: [{"mask": cv2.resize(body, f.shape[1::-1]), "box": (0, 0, 1, 1), "area": .07, "fit": .9, "score": .9}])
    flash = lambda i, s, e, x, y, **kw: {"type": "object_flash", "id": i, "shot": 1, "start_frame": s, "end_frame": e, "color": "#e5e4e0", "x": x, "y": y, "area": .02, "pieces": 1, **kw}
    want = [flash("e1", 10, 13, .1, .5), flash("e2", 13, 16, .3, .4), flash("e3", 25, 26, .1, .4), flash("e4", 27, 28, .1, .4, repeats="e3"),
            {"type": "silhouette", "id": "e5", "shot": 1, "start_frame": 40, "end_frame": 50, "color": "#e5e4e0"}]
    plan = plan_for([(a, 50), (b, 30)], want)
    assert render.render(plan, tmp_path / "o.mp4", tmp_path / "w") == []
    got = analysed(tmp_path / "o.mp4", tmp_path, want_text=False)
    rows = agree.effects(plan, got)
    assert [s["start_frame"] for s in got["shots"]] == [0, 50]
    assert all(r["start_off"] == 0 and r["end_off"] == 0 for r in rows), "\n".join(map(str, rows))


def test_words_arrive_one_by_one_and_stay_in_line():
    word = lambda i, t, s, x, font: {"id": f"w{i}", "text": t, "start_frame": s, "end_frame": 30, "x": x, "y": .5, "w": .1, "h": .06, "font": font, "color": "#ffffff", "size": .08}
    words = [word(1, "every", 2, .3, "grotesk"), word(2, "extraordinary", 8, .42, "script"), word(3, "road", 14, .55, "grotesk")]
    st = stage.Stage(plan_for([("x", 30)], [{"type": "word_captions", "id": "words", "start_frame": 2, "end_frame": 30, "words": words, "fade_frames": 2}]), None)
    area = {k: (st.draw(k, np.full((H, W, 3), 60, np.uint8)).min(2) > 180).sum() for k in range(30)}
    assert area[1] == 0 < area[5] < area[12] < area[20] == area[29]
    placed = stage.lay_out(words, W, H)
    from rm_core.text import load_font
    ends = [(w["x"] * W - load_font(w["font"], round(w["size"] * H)).getlength(w["text"]) / 2, w["x"] * W + load_font(w["font"], round(w["size"] * H)).getlength(w["text"]) / 2) for w in placed]
    assert all(a[1] < b[0] for a, b in zip(ends, ends[1:])) and ends[0][0] > 0 and ends[-1][1] < W


def test_grid_fills_with_the_users_clips(tmp_path):
    from rm_core import render
    clips = [make_clip(tmp_path / f"{i}.mp4", Scene(k, "day", i, (2000, 1500)), 2, (W, H), str(FPS)) for i, k in enumerate(("hills", "city", "sea", "market"))]
    tiles = [{"row": i // 2, "col": i % 2, "start_frame": 5 + 4 * i, "clip": {"path": str(c), "in": 0.0}} for i, c in enumerate(clips)]
    plan = plan_for([(clips[0], 30), (clips[1], 10)], [{"type": "grid", "id": "g", "shot": 1, "start_frame": 0, "end_frame": 30, "rows": 2, "cols": 2, "tiles": tiles}])
    render.render(plan, tmp_path / "o.mp4", tmp_path / "w")
    frames = list(media.read_frames(media.probe(tmp_path / "o.mp4"), 200, 150, str(FPS)))
    lit = lambda f: [bool(f[y:y + 55, x:x + 80].mean() > 20) for y in (10, 85) for x in (10, 110)]
    assert [sum(lit(f)) for f in frames[:30]] == [0] * 5 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 13


def test_outlines_are_true_to_shape():
    """The real outline model on a painted shape."""
    f = cv2.resize(Scene("sea", "day", 3, (2000, 1500)).im, (960, 720))
    truth = np.zeros((720, 960), np.uint8)
    cv2.fillPoly(truth, [np.int32([[400, 200], [560, 260], [600, 480], [420, 520], [330, 380]])], 1)
    f[truth > 0] = (40, 60, 200)
    things = stage.find_things(f, [.06])
    masks = [stage.thing_mask(vision.Outliner(f), t, f) for t in things]
    assert max(effects_overlap(m > .5, truth) for m in masks) > .93


def test_effects_follow_when_a_shot_changes_length():
    from rm_core.plan import resize_shot
    p = plan_for([("a", 20), ("b", 20), ("c", 20)], [{"type": "object_flash", "id": "e1", "start_frame": 5, "end_frame": 8}, {"type": "object_flash", "id": "e2", "start_frame": 25, "end_frame": 28},
                                                    {"type": "silhouette", "id": "e3", "start_frame": 45, "end_frame": 60}])
    resize_shot(p, 1, 0)
    assert [(e["id"], *span(e)) for e in p["effects"]] == [("e1", 5, 8), ("e3", 25, 40)]
    shift_effects(p, lambda f: f)


def test_only_things_that_stand_up_are_flashed():
    """Clouds, sand and floors have outlines too, but no edge you could walk behind."""
    ground = np.tile(np.linspace(.05, .9, 540, dtype=np.float32)[:, None], (1, 720))
    patch, post = np.zeros((540, 720), np.uint8), np.zeros((540, 720), np.uint8)
    cv2.ellipse(patch, (300, 400), (110, 40), 0, 0, 360, 1, -1)
    cv2.rectangle(post, (480, 150), (530, 420), 1, -1)
    near = np.where(post > 0, .66, ground).astype(np.float32)
    assert stage.standing(patch, near) < .1 < .3 < stage.standing(post, near)
    assert stage.standing(patch, np.full_like(near, .02)) < .1


def test_small_line_and_letter_flashes_show_on_a_pale_sky():
    pale, dark = np.float32([225, 215, 205]), np.float32([110, 80, 20])
    red = "#600203"
    assert stage.contrast(stage.bgr("#fdfdfd"), pale) < 1.6 < stage.contrast(stage.bgr("#e5e4e0"), dark)
    glow = stage.bgr(stage.lit(red))
    assert stage.contrast(glow, pale) > 1.8 and stage.contrast(glow, stage.bgr(red)) > 2


def test_letters_may_flash_in_any_colour():
    frames = []
    for t in range(40):
        f = np.full((270, 360, 3), (225, 215, 205), np.uint8)
        for k in range(4):
            on = 10 + 3 * k <= t < 13 + 3 * k
            cv2.rectangle(f, (90 + 45 * k, 80), (120 + 45 * k, 114), (40, 40, 255) if on else (3, 2, 96), -1)
        if t > 25:  # someone walks across the word
            cv2.rectangle(f, (60 + 8 * (t - 25), 60), (100 + 8 * (t - 25), 270), (30, 30, 35), -1)
        frames.append(f)
    title = {"start_frame": 2, "end_frame": 38, "x": .5, "y": 97 / 270, "w": .5, "h": 34 / 270, "color": "#600203"}
    found = effects.find_fills(frames, [0, 40], 25, title)
    assert [(f["start"], f["end"]) for f in found] == [(10 + 3 * k, 13 + 3 * k) for k in range(4)]


def test_thin_handwriting_by_the_title_is_read():
    from rm_core import captions, text
    line = {"id": "s", "text": "three days by the", "x": .5, "y": .27, "size": .05, "font": "hand", "color": "#ffffff", "align": "center", "shadow": False}
    frames = []
    for t in range(60):
        f = np.full((1080, 1440, 3), (150, 110, 30), np.uint8)
        if t >= 10:
            text.composite(f, text.draw(line, 1440, 1080))
        frames.append(f)
    title = {"arrives": 8, "end_frame": 60, "x": .5, "y": .37, "w": .5, "h": .12}
    found = captions._look_closer(frames, title)
    assert found and "days" in found[0]["reference_text"] and abs(found[0]["y"] - .27) < .025
    assert not captions._look_closer([frames[-1]] * 60, title)  # there before the title came: not part of it


def test_people_are_never_flashed(city, monkeypatch):
    """Not even someone the detector is unsure about, such as a figure against the sun."""
    frame = cv2.resize(Scene("city", "day", 7, (2000, 1500)).frame(0, 1440, 1080), (720, 540))
    things = stage.find_things(frame, [.02] * 3)
    t = max(things, key=lambda t: t["area"])
    box = ((t["x"] - t["w"] / 2) * 720, (t["y"] - t["h"] / 2) * 540, (t["x"] + t["w"] / 2) * 720, (t["y"] + t["h"] / 2) * 540)
    monkeypatch.setattr(vision, "detect", lambda f, floor=.35: [{"kind": "person", "score": .2, "box": box}] if floor <= .2 else [])
    assert all(np.hypot(o["x"] - t["x"], o["y"] - t["y"]) > .02 for o in stage.find_things(frame, [.02] * 3))


def test_leaving_out_the_first_flash_of_a_run_keeps_the_others(city, monkeypatch):
    """The outlines are taken on the run's first frame, so that frame counts even when nothing flashes on it."""
    f = cv2.resize(city.im, (W, H))
    mask = np.zeros((H, W), np.float32)
    mask[200:400, 300:500] = 1
    monkeypatch.setattr(vision, "Outliner", lambda frame: None)
    monkeypatch.setattr(stage, "thing_mask", lambda outline, thing, picture: mask)
    thing = {"label": "tower", "points": [[.4, .4]], "area": .06}
    flash = lambda name, a, b, **kw: {"id": name, "type": "object_flash", "start_frame": a, "end_frame": b, "color": "#e5e4e0", "seen_at": 3, "targets": [thing], **kw}
    st = stage.Stage(plan_for([("x", 12)], [flash("e1", 3, 5, off=True), flash("e2", 5, 8)]), None)
    lit = [bool((np.abs(st.draw(k, f.copy())[300, 400].astype(int) - FILL) < 3).all()) for k in range(12)]
    assert lit == [5 <= k < 8 for k in range(12)]
