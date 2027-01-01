"""Effects on the user's own footage: a title behind the scenery, flashing objects, letter flashes, silhouettes, grids and switches.

`prepare` decides, by looking at the chosen footage, what each effect acts on and writes it into the plan.
`Stage` draws the result while the video renders. Nothing here knows any particular clip.
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from . import stick, text, vision
from .plan import fps_of

THINGS = ["tree", "palm tree", "rock", "boat", "building", "window", "tower", "lamp post", "bridge", "fence", "car", "bicycle", "sign", "door", "chair", "table", "umbrella",
          "plant", "flower", "food", "plate", "cup", "bag", "hat", "surfboard", "wheel", "machine", "mountain", "statue", "animal", "roof"]
SCENERY = ["person", "hand", "sky", "cloud", "sea water", "sand", "road", "grass", "wall", "shadow", "reflection of light"]  # never flashed: people have the silhouette, the rest has no shape


def bgr(colour):
    return np.float32(ImageColor.getrgb(colour)[:3][::-1])


def shot_at(plan, frame):
    return next(i for i, s in enumerate(plan["shots"]) if s["start_frame"] <= frame < s["end_frame"])


def source(shot):
    c = shot["clip"]
    return [c["path"], c["in"], c.get("speed", 1.0), c.get("focus_x", .5), c.get("focus_y", .5), c.get("crop", 1.0)]


# ---------- the title ----------

def letters(title, W, H):
    """Each letter of the title as (coverage, x, y) in pixels, sized by the height the title should have."""
    words = " ".join(title["text"].split())
    face = title.get("font", "heavy")
    a, b, c, d = text.load_font(face, 200).getbbox("H")
    size = title["h"] * H * 200 / (d - b)
    limit = title.get("max_w", .88) * W
    if (wide := text.load_font(face, 200).getlength(words) * size / 200) > limit:
        size *= limit / wide
    size = max(8, round(size))
    font = text.load_font(face, size)
    l, t, r, u = font.getbbox(words)
    x0, y0 = title["x"] * W - (l + r) / 2, title["y"] * H - (t + u) / 2
    out = []
    for i, ch in enumerate(words):
        if ch.isspace():
            continue
        a, b, c, d = font.getbbox(ch)
        x, y = x0 + font.getlength(words[:i + 1]) - font.getlength(ch) + a, y0 + b
        im = Image.new("L", (c - a + 4, d - b + 4), 0)
        ImageDraw.Draw(im).text((2 - a + x - math.floor(x), 2 - b + y - math.floor(y)), ch, font=font, fill=255)
        out.append((np.asarray(im, np.float32) / 255, math.floor(x) - 2, math.floor(y) - 2))
    return out


def ink(glyphs, W, H):
    """All letters on one canvas."""
    out = np.zeros((H, W), np.float32)
    for g, x, y in glyphs:
        paste(out, g, x, y)
    return out


def light_up(tint, letter, x, y, colour):
    """One letter in another colour. Its box will not do: an A reaches under the T beside it."""
    own = np.zeros(tint.shape[:2], np.float32)
    paste(own, letter, x, y)
    tint[own > 0] = colour


def paste(canvas, patch, x, y):
    H, W = canvas.shape[:2]
    h, w = patch.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 > x0 and y1 > y0:
        part = canvas[y0:y1, x0:x1]
        np.maximum(part, patch[y0 - y:y1 - y, x0 - x:x1 - x], out=part)


def near_far(near, area):
    """Where a title standing at the back of the scene would be cut: the nearness that separates the backdrop from what is in front, or None."""
    d = near[area]
    if d.size < 50:
        return None
    far = float(np.percentile(d, 8))
    levels = np.clip((d - far) * 400, 0, 255).astype(np.uint8)
    cut, _ = cv2.threshold(levels.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)
    back, front = d[levels <= cut], d[levels > cut]
    if not len(front) or np.median(front) - np.median(back) < .045:
        return None  # one even backdrop: nothing stands in front
    return float(max(far + .02, (np.percentile(back, 90) + np.percentile(front, 25)) / 2))


def fit_title(frames, title, want=None):
    """Try places near the reference's and keep the one that sits best in this scene. `frames` are a few small stills of the shot.

    A good place has something real passing in front of part of the title, every letter still readable, and a calm backdrop.
    """
    h, w = frames[0].shape[:2]
    near = [vision.depth(f, 392) for f in frames]
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    rough = [np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.2), cv2.CV_32F)) for g in grey]
    want = title.get("hidden_always", 0) if want is None else want
    best = None
    for y in np.unique(np.clip(np.r_[title["y"], np.linspace(title["y"] - .12, title["y"] + .24, 10)], title["h"] / 2 + .05, .8)):
        for x in ([.5, .42, .58] if abs(title["x"] - .5) < .06 else [title["x"], .5]):
            glyphs = letters({**title, "x": x, "y": float(y)}, w, h)
            if min(g[1] for g in glyphs) < 0 or max(g[1] + g[0].shape[1] for g in glyphs) > w:
                continue
            full = ink(glyphs, w, h) > .5
            box = np.zeros((h, w), bool)
            ys, xs = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
            m = max(4, (ys[-1] - ys[0]) // 3)
            box[max(0, ys[0] - m):ys[-1] + m, max(0, xs[0] - m):xs[-1] + m] = True
            cuts = [near_far(d, box) for d in near]
            sure = [c for c in cuts if c is not None]
            cut = float(np.median(sure)) if len(sure) * 2 > len(cuts) else None
            hidden, worst = 0.0, 0.0
            if cut is not None:
                front = [d > cut for d in near]
                hidden = float(np.mean([f[full].mean() for f in front]))
                each = [np.mean([(f[max(0, gy):gy + g.shape[0], max(0, gx):gx + g.shape[1]][g[:h - gy, :w - gx] > .5]).mean() for f in front]) for g, gx, gy in glyphs]
                worst = float(max(each))
            backdrop = float(np.mean([d[box].mean() for d in near]))
            busy = float(np.mean([r[box].mean() for r in rough]))
            goal = np.clip(want, .06, .2) if want > 0 else 0
            like = 1.2 * math.exp(-abs(hidden - goal) / .08) if hidden > .008 or not goal else .3
            points = like - 2.2 * max(0, worst - .55) - 3 * max(0, hidden - .3) - 1.1 * abs(y - title["y"]) - .5 * abs(x - title["x"]) - 1.2 * backdrop - .03 * busy
            if best is None or points > best["points"]:
                best = {"points": float(points), "x": float(x), "y": round(float(y), 4), "cut": cut, "hidden": round(hidden, 3), "worst_letter": round(worst, 3)}
                back = ~(np.mean(near, 0) > cut) & box if cut is not None else box
                best["backdrop"] = np.median(np.concatenate([f[back] for f in frames]), 0)
    return best


def luminance(colour):
    c = np.float32(colour) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return float(c @ np.float32([.0722, .7152, .2126]))


def contrast(a, b):
    a, b = sorted((luminance(a), luminance(b)))
    return (b + .05) / (a + .05)


def title_colour(wanted, backdrop):
    """The reference's colour if it can be read on this backdrop, else a light or dark one that can."""
    if contrast(bgr(wanted), backdrop) >= 2.6:
        return wanted
    return max(("#f4efe6", "#1b1512"), key=lambda c: contrast(bgr(c), backdrop))


def lit(colour):
    """The same colour as if a light came on behind it."""
    hsv = cv2.cvtColor(np.uint8([[bgr(colour)]]), cv2.COLOR_BGR2HSV)[0, 0]
    b, g, r = cv2.cvtColor(np.uint8([[[hsv[0], round(hsv[1] * .85), 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------- things to flash ----------

def standing(part, near):
    """How sharply a piece's edge drops to what is behind it, 0..1. Trees, rocks and towers stand in front of something;
    a patch of cloud, wet sand or floor runs on into its surroundings."""
    k, near = np.ones((3, 3), np.uint8), cv2.resize(near, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    part = cv2.resize(part, near.shape[::-1], interpolation=cv2.INTER_NEAREST)

    def beside(where):
        share = cv2.blur(where.astype(np.float32), (11, 11))
        return cv2.blur(near * where, (11, 11)) / np.maximum(share, 1e-6), share > .08
    inside, a = beside(cv2.erode(part, k, iterations=2))
    outside, b = beside(1 - cv2.dilate(part, k, iterations=2))
    rim = (cv2.dilate(part, k) > cv2.erode(part, k)) & a & b
    rim[:3] = rim[-3:] = rim[:, :3] = rim[:, -3:] = False
    if rim.sum() < 8:
        return 0.0
    return float(np.percentile(((inside - outside) / (.05 + np.maximum(inside, outside)))[rim], 75))


def find_things(frame, sizes, most=8, quick=False):
    """Separate, nameable things in a picture that would flash well, best first: [{points, area, label, x, y, w, h, good}].

    `quick` asks about fewer places and does not name what it finds, which is enough to compare pictures.
    """
    h, w = frame.shape[:2]
    outline = vision.Outliner(frame)
    boxes = vision.detect(frame, .12)
    folk = [d["box"] for d in boxes if d["kind"] == "person"]  # even a doubtful person is never flashed
    boxes = [d for d in boxes if d["score"] >= .4]
    cols, rows = (6, 5) if quick else (9, 7)
    spots = [[(w * (i + .5) / cols, h * (j + .5) / rows, 1)] for j in range(rows) for i in range(cols)]
    spots += [[((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2, 1)] for b in boxes if b["kind"] != "person"]
    typical = float(np.exp(np.mean(np.log(np.clip(sizes, 1e-3, .2)))))
    found = []
    edge = cv2.GaussianBlur(frame, (0, 0), 1.5).astype(np.float32)
    near = vision.depth(frame, 336)
    for group, trio in zip(spots, outline.at(spots)):
        for score, firm, low in trio:
            if score < .8 or firm < .85:
                continue
            part = low[:round(256 * outline.size[1] / 1024), :round(256 * outline.size[0] / 1024)] > 0
            area = float(part.mean())
            if not .0012 < area < .22:
                continue
            ys, xs = np.flatnonzero(part.any(1)), np.flatnonzero(part.any(0))
            H, W = part.shape
            sides = (ys[0] == 0) + (xs[0] == 0) + (ys[-1] == H - 1) + (xs[-1] == W - 1)
            if sides >= 2 and area > .06 or xs[-1] - xs[0] > .8 * W:
                continue
            solid = area * H * W / ((ys[-1] - ys[0] + 1) * (xs[-1] - xs[0] + 1))
            if solid < .16 or any((part & o["part"]).sum() > .35 * min(part.sum(), o["part"].sum()) and o["good0"] >= score * firm for o in found):
                continue
            big = cv2.resize(part.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            if any(big[int(a[1]):int(a[3]), int(a[0]):int(a[2])].sum() > .4 * big.sum() for a in folk):
                continue
            rim, core = cv2.dilate(big, np.ones((13, 13), np.uint8)) - cv2.dilate(big, np.ones((5, 5), np.uint8)), cv2.erode(big, np.ones((5, 5), np.uint8))
            if core.sum() < 20 or rim.sum() < 20:
                continue
            stands_out = float(np.linalg.norm(edge[core > 0].mean(0) - edge[rim > 0].mean(0)))
            # A white fill on a white thing shows nothing.
            pale = float(edge[core > 0].min(1).mean())
            if stands_out < 14 or pale > 215:
                continue
            if standing(big, near) < .17:
                continue
            found = [o for o in found if (part & o["part"]).sum() <= .35 * min(part.sum(), o["part"].sum())]
            found.append({"points": [[round(group[0][0] / w, 4), round(group[0][1] / h, 4)]], "area": area, "part": part, "big": big, "good0": score * firm,
                          "x": float((xs[0] + xs[-1] + 1) / 2 / W), "y": float((ys[0] + ys[-1] + 1) / 2 / H), "w": float((xs[-1] - xs[0] + 1) / W), "h": float((ys[-1] - ys[0] + 1) / H),
                          "good": score * firm + .25 * min(1, stands_out / 60) - .12 * abs(math.log(area / typical)) - .2 * sides + .15 * min(1, solid / .5)})
    if quick or not found:
        return found
    crops = []
    for o in found:
        x0, x1, y0, y1 = (o["x"] - o["w"] * .8) * w, (o["x"] + o["w"] * .8) * w, (o["y"] - o["h"] * .8) * h, (o["y"] + o["h"] * .8) * h
        x0, y0, x1, y1 = int(max(0, x0 - 8)), int(max(0, y0 - 8)), int(min(w, x1 + 8)), int(min(h, y1 + 8))
        crop, keep = frame[y0:y1, x0:x1].copy(), o["big"][y0:y1, x0:x1] > 0
        crop[~keep] = (crop[~keep] * .3 + 90).astype(np.uint8)
        crops.append(crop)
    out = []
    for o, (label, belief) in zip(found, vision.name(vision.describe(crops), THINGS + SCENERY)):
        if label in SCENERY and (belief > .4 or label in ("person", "hand")):
            continue
        o["label"], o["good"] = label if label in THINGS else "shape", o["good"] + (.35 * belief if label in THINGS else -.3)
        out.append({k: v for k, v in o.items() if k not in ("part", "big", "good0")})
    return sorted(out, key=lambda o: -o["good"])[:most]


def thing_mask(outline, thing, picture):
    """The full outline of a stored thing on the frame it was chosen on."""
    h, w = picture.shape[:2]
    trio = outline.at([[(x * w, y * h, 1) for x, y in thing["points"]]])[0]
    share = lambda low: (low[:round(256 * outline.size[1] / 1024), :round(256 * outline.size[0] / 1024)] > 0).mean()
    low = min(trio, key=lambda t: abs(math.log(max(share(t[2]), 1e-5) / thing["area"])))[2]
    return stick.soften(outline.full(low), picture, middle=.3)


def runs(plan):
    """Object flashes that belong together: same shot, hardly a pause between them."""
    out = []
    for e in sorted((e for e in plan.get("effects", []) if e["type"] == "object_flash"), key=lambda e: e["start_frame"]):
        if out and shot_at(plan, e["start_frame"]) == shot_at(plan, out[-1][-1]["start_frame"]) and e["start_frame"] - out[-1][-1]["end_frame"] <= 2:
            out[-1].append(e)
        else:
            out.append([e])
    return out


def share_out(run, things):
    """Give each flash of a run its thing(s), as close as possible to where the reference flashed. Returns how many flashes went without."""
    free, chosen, missing = list(things), {}, 0
    for e in run:
        if e.get("repeats") in chosen:
            e["targets"] = chosen[e["repeats"]]
        elif free:
            place = lambda t: t["good"] - .6 * math.hypot(t["x"] - e["x"], t["y"] - e["y"])
            several = min(3, e.get("pieces", 1)) if len(run) == 1 or any(o.get("repeats") for o in run) else 1  # a strobe may hold several things
            e["targets"] = sorted(free, key=place, reverse=True)[:several]
            free = [t for t in free if t not in e["targets"]]
        elif len(things) > 1:  # fewer things than flashes: go round again, never the same one twice running
            done = [o["targets"][0] for o in run if o.get("targets")]
            e["targets"] = [next(t for t in things if t is not done[-1])]
        else:
            e["targets"], missing = [], missing + 1
        chosen[e["id"]] = e["targets"]
        e["object"] = e["targets"][0]["label"] if e["targets"] else None
    return missing


# ---------- preparing a plan ----------

def stills(plan, index, wanted, workdir, short=540):
    """A few frames of one planned shot, as they will be framed, without the colour match. `wanted` counts from the shot's start."""
    from .render import Shot
    out = plan["output"]
    k = short / min(out["width"], out["height"])
    small = {**plan, "output": {**out, "width": 2 * round(out["width"] * k / 2), "height": 2 * round(out["height"] * k / 2)}, "grade": None}
    shot, got = Shot(plan["shots"][index], small, 0, 0, workdir), {}
    for k, f in enumerate(shot.frames):
        if k in wanted:
            got[k] = np.array(f)
        if k >= max(wanted):
            break
    shot.frames.close()
    return [got[k] for k in wanted]


def three(shot):
    n = shot["end_frame"] - shot["start_frame"]
    return sorted({min(n - 1, int(n * u)) for u in (.12, .5, .9)})


def prepare(plan, workdir):
    """Decide what every effect acts on. Only looks again at shots whose footage changed. Returns warnings."""
    said, effects = [], plan.get("effects", [])
    title = next((e for e in effects if e["type"] == "title"), None)
    if title:
        i = shot_at(plan, title["start_frame"])
        key = [source(plan["shots"][i]), title["text"], title.get("size_x", 1), title.get("moved"), plan["output"]["width"]]
        if not title["text"].strip():
            if title.get("on", True):
                said.append("The title has no words yet, so it was left out.")
        elif title.get("made_for") != key:
            said += place_title(plan, title, i, workdir)
            title["made_for"] = key
    for run in runs(plan):
        i = shot_at(plan, run[0]["start_frame"])
        key = source(plan["shots"][i])
        if run[0].get("made_for") == key:
            continue
        at = run[0]["start_frame"] - plan["shots"][i]["start_frame"]
        frame = stills(plan, i, [at], workdir)[0]
        missing = share_out(run, find_things(frame, [e["area"] for e in run], len(run) + 2))
        for e in run:
            e.update(seen_at=run[0]["start_frame"], made_for=key)
        if missing:
            said.append(f"Shot {i + 1} has {len(run) - missing} of the reference's {len(run)} object flashes: its picture has too few clear, separate things.")
    for e in effects:
        if e["type"] != "silhouette" or e["end_frame"] >= plan["shots"][-1]["end_frame"]:
            continue
        i = shot_at(plan, e["end_frame"])
        key = source(plan["shots"][i])
        if e.get("made_for") == key:
            continue
        who = vision.people(stills(plan, i, [0], workdir)[0], .4)
        e.update(made_for=key, on=bool(who) and who[0]["area"] > .012 and who[0]["fit"] > .5)
        if not e["on"]:
            said.append(f"The silhouette before shot {i + 1} was left out: that shot does not open on a clear person.")
    vision.release()
    return said


def place_title(plan, title, i, workdir):
    said, shot = [], plan["shots"][i]
    frames = stills(plan, i, three(shot), workdir)
    asked = title.setdefault("asked", {k: title[k] for k in ("x", "y", "h", "color")})
    spec = {**title, **asked, "h": asked["h"] * title.get("size_x", 1)}
    fixed = title.get("moved")
    if fixed:
        spec.update(fixed)
    fit = fit_title(frames, spec)
    if fit is None:
        raise text_error(title)
    title.update(x=fit["x"], y=fit["y"], h=spec["h"], cut=fit["cut"], hidden=fit["hidden"], w=round(title_width(spec, plan), 4))
    if fixed:
        title.update(fixed)
    title["color"] = title_colour(asked["color"], fit["backdrop"])
    if title["color"] != asked["color"]:
        said.append("The title's colour was changed: the reference's could not be read on this picture.")
    line = title.get("subline")
    if line:  # a white line and white flashes vanish on a pale sky
        wanted = line.setdefault("asked_color", line["color"])
        line["color"] = wanted if contrast(bgr(wanted), fit["backdrop"]) >= 2 else title["color"]
    if title.get("behind") and fit["hidden"] < .008:
        said.append("Nothing in the opening shot stands in front of the title, so it is not partly hidden as in the reference.")
    # Letter flashes: one per letter of our word, sharing the reference's stretch of time.
    flashes = [e for e in plan["effects"] if e["type"] == "letter_flash"]
    if flashes:
        a, b = min(e["start_frame"] for e in flashes), max(e["end_frame"] for e in flashes)
        a, b = title.setdefault("letters_from", a), title.setdefault("letters_to", b)
        count = sum(not c.isspace() for c in title["text"])
        marks = [a + round((b - a) * k / count) for k in range(count + 1)]
        model = {"asked_color": flashes[0]["color"], **flashes[0]}
        model["color"] = model["asked_color"] if contrast(bgr(model["asked_color"]), fit["backdrop"]) >= 1.6 else lit(title["color"])
        plan["effects"] = [e for e in plan["effects"] if e["type"] != "letter_flash"]
        plan["effects"] += [{**model, "id": f"l{k + 1}", "letter": k + 1, "start_frame": marks[k], "end_frame": marks[k + 1]} for k in range(count) if marks[k + 1] > marks[k]]
        plan["effects"].sort(key=lambda e: e["start_frame"])
    return said


def title_width(title, plan):
    W, H = plan["output"]["width"], plan["output"]["height"]
    g = letters({**title, "x": .5, "y": .5}, W, H)
    return (max(x + p.shape[1] for p, x, _ in g) - min(x for _, x, _ in g)) / W


def text_error(title):
    from .cli import ToolError
    return ToolError(f"The title {title['text']!r} does not fit the picture", "Use fewer letters or make it smaller.")


def judge(plan, workdir):
    """A closer look at a candidate moment for a shot with an effect: extra points for footage the effect works on."""
    from .footage import place
    effects = plan.get("effects", [])
    title = next((e for e in effects if e["type"] == "title"), None)

    def look(i, option):
        shot = {**plan["shots"][i]}
        place(shot, option)
        trial = {**plan, "shots": [*plan["shots"][:i], shot, *plan["shots"][i + 1:]]}
        points = 0.0
        a, b = shot["start_frame"], shot["end_frame"]
        if any(e["type"] == "silhouette" and e["end_frame"] == a for e in effects):
            views = [vision.people(f, .4) for f in stills(trial, i, sorted({0, *three(shot)}), workdir)]
            who = views[0]
            points += (.6 * who[0]["fit"] - .2 + .1 * (.02 < who[0]["area"] < .3)) if who else -1.0
            points -= .6 if who and (who[0]["mask"][:3] > .5).any() else 0  # a silhouette without its head is no silhouette
            if who:  # someone a post or a passer-by covers later is a poor payoff
                area = [sum(p["area"] for p in v if p["area"] > .3 * who[0]["area"]) for v in views]
                points -= .8 * (1 - min(area) / area[0])
        if title and a <= title["start_frame"] < b:
            fit = fit_title(stills(trial, i, three(shot), workdir), {**title, "text": title["text"] or title["reference_text"]})
            points += .45 * np.clip(fit["points"], -1, 1.2) if fit else -1.0
        mine = [r for r in runs(plan) if a <= r[0]["start_frame"] < b]
        if mine:
            run = max(mine, key=len)
            things = find_things(stills(trial, i, [run[0]["start_frame"] - a], workdir)[0], [e["area"] for e in run], quick=True)
            different = min(4, sum(not e.get("repeats") for e in run))
            points += .7 * min(1, len(things) / different) + .15 * (np.mean([t["good"] for t in things]) - 1 if things else 0)
        return float(points)
    return look


# ---------- drawing ----------

class Front:
    """What stands in front of the title, frame by frame: measured every few frames, carried along the picture's movement in between."""

    def __init__(self, cut, box, every=3):
        self.cut, self.box, self.every, self.count = cut, box, every, 0
        self.mask = self.grey = None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def at(self, frame):
        """Coverage 0..1 of nearer things inside the box."""
        h, w = frame.shape[:2]
        k = 480 / max(h, w)
        small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        moved = None
        if self.mask is not None:
            f = self.flow.calc(grey, self.grey, None)
            ys, xs = np.mgrid[:grey.shape[0], :grey.shape[1]].astype(np.float32)
            moved = cv2.remap(self.mask, xs + f[..., 0], ys + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if self.count % self.every == 0:
            near = cv2.resize(vision.depth(frame), grey.shape[::-1], interpolation=cv2.INTER_AREA)
            fresh = np.clip((near - self.cut) / .03 + .5, 0, 1)
            moved = fresh if moved is None else .65 * fresh + .35 * moved
        self.mask, self.grey, self.count = moved, grey, self.count + 1
        x0, y0, x1, y1 = self.box
        full = cv2.warpAffine(self.mask, np.float32([[w / grey.shape[1], 0, -x0], [0, h / grey.shape[0], -y0]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return stick.soften(full, frame[y0:y1, x0:x1], max(3, round(.006 * w)))


class Stage:
    """Draws a prepared plan's effects onto frames, which must come in order."""

    def __init__(self, plan, first_frame_of):
        """`first_frame_of(i)` returns the finished first frame of shot i, for the silhouettes."""
        self.plan, self.first_frame_of = plan, first_frame_of
        self.W, self.H, self.fps = plan["output"]["width"], plan["output"]["height"], float(fps_of(plan))
        effects = [e for e in plan.get("effects", []) if not e.get("off")]
        self.title = next((e for e in effects if e["type"] == "title" and e["text"].strip() and "cut" in e), None)
        self.letter_flashes = [e for e in effects if e["type"] == "letter_flash"]
        self.flashes = [e for e in effects if e["type"] == "object_flash" and e.get("targets")]
        self.shapes = [e for e in effects if e["type"] == "silhouette" and e.get("on")]
        self.others = [e for e in effects if e["type"] in ("bw_to_colour", "negative", "light_leak", "grid", "word_captions") and e.get("on", True)]
        self.followed, self.kept, self.warnings = {}, {}, []
        self._set_title()
        # Worked out before the first frame: opening a second big clip in the middle of a render costs memory.
        self.outlines = {e["end_frame"]: self._outline(e) for e in self.shapes}

    # The title

    def _set_title(self):
        self.glyphs = None
        if not (t := self.title):
            return
        self.glyphs = letters(t, self.W, self.H)
        x0, y0 = min(x for _, x, _ in self.glyphs), min(y for _, _, y in self.glyphs)
        x1, y1 = max(x + g.shape[1] for g, x, _ in self.glyphs), max(y + g.shape[0] for g, _, y in self.glyphs)
        self.sub = None
        line = t.get("subline")
        if line and line["text"].strip():
            size = max(10, round(max(line["size"] * self.H * .8, .42 * (y1 - y0))))
            spec = {**line, "x": t["x"], "y": 0, "size": size / self.H, "align": "center", "shadow": False}
            bgr_, alpha, x, _ = text.draw(spec, self.W, self.H)
            rows = np.flatnonzero(alpha[..., 0].max(1) > .3)
            gap = round(line.get("gap", .02) * self.H * .35)
            y = y0 - gap - rows[-1] if line.get("above", True) else y1 + gap - rows[0]
            self.sub = (alpha[..., 0], bgr(line["color"]), x, max(4 - rows[0], y))
            y0, y1 = min(y0, self.sub[3]), max(y1, self.sub[3] + alpha.shape[0])
            x0, x1 = min(x0, x), max(x1, x + alpha.shape[1])
        m = round(.02 * self.W)
        slack = round(max([abs(v) for v in t.get("path", [])] or [0]) * self.H) if t.get("entrance") != "none" else 0
        if t.get("anchor", {}).get("to") == "scene":
            m = max(self.W, self.H)  # it may travel anywhere
        self.box = [max(0, x0 - m), max(0, y0 - m - slack), min(self.W, x1 + m), min(self.H, y1 + m + slack)]
        self.front = Front(t["cut"], self.box) if t.get("cut") is not None and t.get("behind", True) else None
        self.camera = None

    def _draw_title(self, n, f, clean):
        t, (x0, y0, x1, y1) = self.title, self.box
        first, settled = t["start_frame"], t["start_frame"] + (len(t.get("path", [])) if t.get("entrance") in ("drop", "rise") else 0)
        keep = 1 - self.front.at(clean) if self.front else None
        cover, tint = np.zeros((y1 - y0, x1 - x0), np.float32), np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        tint[:] = bgr(t["color"])
        drop, smear = 0, 0
        if n < settled:
            path = [*t["path"], 0.0]
            k = n - first
            drop, smear = path[k] * self.H, abs(path[k] - path[k + 1]) * self.H * .6
        lit = next((e for e in self.letter_flashes if e["start_frame"] <= n < e["end_frame"]), None)
        for i, (g, x, y) in enumerate(self.glyphs, 1):
            paste(cover, g, x - x0, y - y0 + round(drop))
            if lit and lit["letter"] == i:
                light_up(tint, g, x - x0, y - y0 + round(drop), bgr(lit["color"]))
        if smear > 1.5:
            k = int(smear) | 1
            cover = cv2.blur(cover, (1, k))
        if self.sub and n >= t["subline"]["start_frame"]:
            a, colour, x, y = self.sub
            fade = min(1, (n - t["subline"]["start_frame"] + 1) / (t["subline"].get("fade_frames", 3) + 1))
            layer = np.zeros_like(cover)
            paste(layer, a * fade, x - x0, y - y0)
            tint = tint * (1 - layer[..., None]) + colour * layer[..., None]
            cover = np.maximum(cover, layer)
        if t.get("anchor", {}).get("to") == "scene":
            cover, tint = self._with_scene(n, settled, clean, cover, tint)
        if keep is not None:
            cover = cover * keep
        blend(f[y0:y1, x0:x1], tint, cover)

    def _with_scene(self, n, settled, clean, cover, tint):
        """Move the title with the backdrop it stands in front of, not with what passes nearer the camera."""
        if n < settled:
            return cover, tint
        x0, y0, x1, y1 = self.box
        if self.camera is None:
            back = np.zeros((self.H, self.W), np.float32)
            tops, bottoms = [y for _, _, y in self.glyphs], [y + g.shape[0] for g, _, y in self.glyphs]
            back[max(0, min(tops) - self.H // 5):max(bottoms) + self.H // 5] = 1
            if self.front:
                full = cv2.resize(self.front.mask, (self.W, self.H))
                back *= full < .3
            self.camera = stick.Follower(clean, back if back.mean() > .03 else np.ones_like(back))
        M = self.camera.at(clean)
        M = np.float32([[M[0, 0], M[0, 1], M[0, 0] * x0 + M[0, 1] * y0 + M[0, 2] - x0], [M[1, 0], M[1, 1], M[1, 0] * x0 + M[1, 1] * y0 + M[1, 2] - y0]])
        return stick.carry(cover, M), cv2.warpAffine(tint, M, cover.shape[::-1], borderMode=cv2.BORDER_REPLICATE)

    # Everything else

    def _flash(self, n, f, clean, e):
        run = e["seen_at"]
        if run not in self.followed:
            return
        for t in e["targets"]:
            mask, follower = self.followed[run][tuple(t["points"][0])]
            blend(f, bgr(e["color"]), stick.carry(mask, follower.at(clean)) if n > run else mask)

    def _start_run(self, n, clean):
        for e in self.flashes:
            if e["seen_at"] == n and n not in self.followed:
                outline, things = vision.Outliner(clean), {}
                for o in self.flashes:
                    for t in o["targets"] if o["seen_at"] == n else ():
                        if tuple(t["points"][0]) not in things:
                            mask = thing_mask(outline, t, clean)
                            things[tuple(t["points"][0])] = (mask, stick.Follower(clean, mask))
                self.followed = {n: things}  # earlier runs are over

    def draw(self, n, frame):
        """Draw everything that belongs on frame n. `frame` is changed in place and returned."""
        busy = [e for e in self.others if e["start_frame"] <= n < e["end_frame"]]
        for e in busy:
            if e["type"] == "grid":
                frame = self._grid(n, e)
        flashing = [e for e in self.flashes if e["start_frame"] <= n < e["end_frame"]]
        titled = self.title and self.title["start_frame"] <= n < self.title["end_frame"]
        starting = any(e["seen_at"] == n for e in self.flashes)  # even when the run's own first flash is switched off
        if titled or flashing or starting:
            clean = frame.copy()
            if titled:
                self._draw_title(n, frame, clean)
            if starting:
                self._start_run(n, clean)
            for e in flashing:
                self._flash(n, frame, clean, e)
        for e in self.shapes:
            if e["start_frame"] <= n < e["end_frame"]:
                blend(frame, bgr(e["color"]), self.outlines[e["end_frame"]])
        for e in busy:
            if e["type"] == "bw_to_colour":
                frame[:] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[..., None]
            elif e["type"] == "negative":
                np.subtract(255, frame, out=frame)
            elif e["type"] == "light_leak":
                leak(frame, e, n)
            elif e["type"] == "word_captions":
                self._words(n, frame, e)
        return frame

    def _outline(self, e):
        """The people the next shot opens on, exactly where they will stand."""
        first = self.first_frame_of(shot_at(self.plan, e["end_frame"]))
        who = vision.people(first, .4)
        who = [p for p in who if p["area"] > .3 * who[0]["area"]]
        return stick.soften(np.max([p["mask"] for p in who], 0), first, middle=.38) if who else np.zeros((self.H, self.W), np.float32)

    def _grid(self, n, e):
        """Tiles of other moments light up one by one on black."""
        if e["id"] not in self.kept:
            self.kept[e["id"]] = grid_tiles(self.plan, e)
        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        for (y, x, start), film in self.kept[e["id"]]:
            if n >= start and film:
                tile = cv2.imdecode(film[min(n - start, len(film) - 1)], cv2.IMREAD_COLOR)
                canvas[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
        return canvas

    def _words(self, n, frame, e):
        if e["id"] not in self.kept:
            self.kept[e["id"]] = [(w, text.draw(w, self.W, self.H)) for w in lay_out(e["words"], self.W, self.H)]
        for w, art in self.kept[e["id"]]:
            if w["start_frame"] <= n < w["end_frame"]:
                text.composite(frame, art, min(1, (n - w["start_frame"] + 1) / (e.get("fade_frames", 2) + 1)))


def blend(region, colour, cover):
    """Lay a colour (one, or one per pixel) over a region with soft coverage, touching only the rows that need it."""
    rows, cols = np.flatnonzero(cover.max(1) > .004), np.flatnonzero(cover.max(0) > .004)
    if not len(rows):
        return
    part = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    a = cover[part][..., None]
    c = colour[part] if getattr(colour, "ndim", 1) == 3 else colour
    region[part] = (region[part] * (1 - a) + c * a + .5).astype(np.uint8)


def leak(frame, e, n):
    """A warm glow from the side that swells to its peak and fades."""
    h, w = frame.shape[:2]
    a, m, b = e["start_frame"], e["peak_frame"], e["end_frame"]
    u = (n - a + 1) / (m - a + 1) if n <= m else (b - n) / max(1, b - m)
    ys, xs = np.mgrid[:h // 8, :w // 8].astype(np.float32)
    far = np.hypot((xs / (w // 8) - e["x"]) / .55, (ys / (h // 8) - e["y"]) / .75)
    glow = cv2.resize(np.exp(-far ** 2 * 1.4), (w, h)) * np.float32(np.sin(np.clip(u, 0, 1) * np.pi / 2) ** 2 * e["strength"])
    light = glow[..., None] * bgr(e["color"])
    frame[:] = (255 - (255 - frame) * (1 - light / 255)).clip(0, 255).astype(np.uint8)


def grid_tiles(plan, e):
    """Decode every tile, one after the other, and keep it as small pictures."""
    from . import media
    W, H, fps = plan["output"]["width"], plan["output"]["height"], fps_of(plan)
    out = []
    for t in e["tiles"]:
        c = t.get("clip")
        x0, x1, y0, y1 = (round(v) for v in (t["col"] * W / e["cols"], (t["col"] + 1) * W / e["cols"], t["row"] * H / e["rows"], (t["row"] + 1) * H / e["rows"]))
        film = []
        if c:
            info, w, h = media.probe(c["path"]), x1 - x0, y1 - y0
            k = max(w / info["width"], h / info["height"])
            fw, fh = w / (info["width"] * k), h / (info["height"] * k)
            crop = (min(max(c.get("focus_x", .5) - fw / 2, 0), 1 - fw), min(max(c.get("focus_y", .5) - fh / 2, 0), 1 - fh), fw, fh)
            for f in media.read_frames(info, media.even(w), media.even(h), fps, start=c["in"], count=e["end_frame"] - t["start_frame"], crop=crop, speed=c.get("speed", 1.0)):
                film.append(cv2.imencode(".jpg", f[:H - y0, :W - x0], [cv2.IMWRITE_JPEG_QUALITY, 93])[1])
        out.append(((y0, x0, t["start_frame"]), film))
    return out


def lay_out(words, W, H):
    """Our words are not as wide as the reference's: put every line's words side by side again around the same middle."""
    words = [dict(w) for w in words if w["text"].strip()]
    lines = []
    for w in words:
        line = next((l for l in lines if abs(l[0]["y"] - w["y"]) < .02 and any(o["start_frame"] < w["end_frame"] and w["start_frame"] < o["end_frame"] for o in l)), None)
        if line:
            line.append(w)
        else:
            lines.append([w])
    for line in lines:
        width = lambda w: text.load_font(w["font"], max(8, round(w["size"] * H))).getlength(w["text"]) / W
        gap = .28 * np.mean([w["size"] for w in line]) * H / W
        ref = min(w["x"] - w["w"] / 2 for w in line), max(w["x"] + w["w"] / 2 for w in line)
        total = sum(width(w) for w in line) + gap * (len(line) - 1)
        if total > .92:
            for w in line:
                w["size"] *= .92 / total
            gap *= .92 / total
            total = .92
        x = min(max((ref[0] + ref[1]) / 2 - total / 2, .04), .96 - total)
        for w in line:
            w["x"] = x + width(w) / 2
            x += width(w) + gap
            w.setdefault("shadow", True)
    return words
