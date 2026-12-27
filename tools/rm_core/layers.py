"""Edits made of layers (recipes, "schema": 3): from a measured reference to a finished video of the user's own clips.

scene.py says what a recipe is, compose.py draws it. This file does the work around that: what each piece of footage has to be, which moments of the user's
clips fill the places, the colour, the sound, the finished file, and an honest account of what was copied.
"""
import copy
import math
import os
import shutil
import wave
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import cli, compose, footage, grade, media, scene, sources, subject, text, vision
from .plan import fps_of, read_json, write_json

LIGHTS = ("day", "sunset", "night")


# ---------- words and marks on the screen ----------

def dress(reel, plan, marks, texts):
    """Turn what is fixed on the screen into layers: lettering becomes a place for the user's words, lines and crosses are drawn. Returns marks nothing could be made of."""
    layers, unknown = [], []
    H = reel.h
    # Behind lettering that stays while the pictures change, the middle value of many frames is a blur: the lettering is left standing.
    calm, full = calm_pictures(reel, plan["frames"], [(m["start"], m["end"]) for m in marks])
    if full:
        plan["grain"] = grade.measure(full)["grain"]

    def picture(m):
        """The calm picture of the stretch that fits this mark best."""
        fits = [(min(b, m["end"]) - max(a, m["start"])) / (b - a) + .3 * (min(b, m["end"]) - max(a, m["start"])) / (m["end"] - m["start"]) for a, b in calm]
        return calm[list(calm)[int(np.argmax(fits))]] if fits else None
    for m in marks:
        x, y, w, h = m["box"]
        im = picture(m)
        span = [int(m["start"]), int(m["end"])]
        ink = ink_of(im, m) if im is not None else "#ffffff" if m["ink"] > 0 else "#000000"
        if m["kind"] == "line":
            twin = next((n for n in layers if str(n.get("id", "")).startswith("line") and together(grown(n["box"]), grown(m["box"])) > .5), None)
            if twin:
                twin["span"] = [min(twin["span"][0], span[0]), max(twin["span"][1], span[1])]
            else:
                layers.append({"kind": "paint", "id": f"line_{len(layers) + 1}", "fill": ink, "box": m["box"], "span": span})
            continue
        lines = read_small(im, m) if im is not None else []
        if lines:
            for said, box, weight in lines:
                add_words(plan, layers, said, box, weight, ink, span, reel)
        elif im is not None and crossed(im, m):
            layers.append({"kind": "paint", "id": f"cross_{len(layers) + 1}", "shape": "cross", "stroke": round(max(.0012, .12 * h), 4), "fill": ink, "box": m["box"], "span": span})
        else:
            unknown.append({k: m[k] for k in ("box", "start", "end")})
    for t in texts:
        box = [t["x"] - t.get("w", .5) / 2, t["y"] - t.get("h", t["size"]) / 2, t.get("w", .5), t.get("h", t["size"])]
        clash = any(n["kind"] == "text" and together(n["box"], box) > .4 and n["span"][0] < t["end_frame"] and n["span"][1] > t["start_frame"] for n in layers)
        if clash or not t.get("reference_text", "").strip():
            continue
        span = [int(t["start_frame"]), int(min(t["end_frame"], plan["frames"]))]
        if plan["parts"] and span[1] - span[0] < .6 * reel.fps:  # pictures that keep growing or shrinking: lettering that is gone at once was a sign in one of them
            continue
        if t.get("box"):
            layers.append({"kind": "paint", "id": f"plate_{len(layers) + 1}", "fill": t["box"], "span": span, "box": [round(v, 4) for v in (box[0] - .015, box[1] - .008, box[2] + .03, box[3] + .016)]})
        name = f"t{len(plan['words']) + 1}"
        plan["words"][name] = {"text": "", "reference": t["reference_text"], "start": span[0], "end": span[1]}
        layers.append({"kind": "text", "id": f"words_{name}", "words": name, "font": t["font"], "size": t["size"], "color": t["color"], "align": t.get("align", "center"),
                       "box": [round(v, 4) for v in box], "span": span})
    plan["scene"] += layers
    return unknown


def calm_pictures(reel, n, spans, most=6, each=11):
    """{(start, end): middle value of frames spread over it} for the stretches that matter most, read in one pass; plus a few frames at full size."""
    count = Counter(spans)
    chosen = [q for q, _ in sorted(count.items(), key=lambda q: -q[1] * (q[0][1] - q[0][0]))[:most - 1]]
    chosen = list(dict.fromkeys([(0, n), *chosen])) if spans else []
    want, whole = {}, set(np.linspace(n * .05, n * .95, 6).astype(int).tolist())
    for q in chosen:
        for t in np.unique(np.linspace(q[0] + 1, max(q[0] + 1, q[1] - 2), each).astype(int)):
            want.setdefault(min(int(t), n - 1), []).append(q)
    k = min(1.0, 1600 / max(reel.w, reel.h))
    got, full = {q: [] for q in chosen}, []
    for t, f in enumerate(media.read_frames(reel.info, media.even(reel.w * k), media.even(reel.h * k), reel.info["fps"])):
        for q in want.get(t, ()):
            got[q].append(np.array(f))
        if t in whole:
            full.append(np.array(f))
    return {q: np.median(np.stack(v), 0).astype(np.uint8) for q, v in got.items() if v}, full


def cut_out(im, box, pad=0.0):
    h, w = im.shape[:2]
    x, y, bw, bh = box
    x0, y0, x1, y1 = (x * w - pad * bh * h, y * h - pad * bh * h, (x + bw) * w + pad * bh * h, (y + bh) * h + pad * bh * h)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    return im[y0:max(y0 + 1, math.ceil(y1)), x0:max(x0 + 1, math.ceil(x1))], x0, y0


def bright_ink(im, m):
    """Is a mark lighter than what is around it? The further of its two extremes from the surroundings is the mark."""
    c, _, _ = cut_out(im, m["box"])
    ring, _, _ = cut_out(im, m["box"], .6)
    y, around = (cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype(np.float32) for q in (c, ring))
    base = np.median(np.concatenate([around[:2].ravel(), around[-2:].ravel(), around[:, :2].ravel(), around[:, -2:].ravel()]))
    return np.percentile(y, 95) - base >= base - np.percentile(y, 5)


def ink_of(im, m):
    """The colour of a mark, and nearly white or black called what it is."""
    c, _, _ = cut_out(im, m["box"])
    y = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    light = bright_ink(im, m)
    pick = y >= np.percentile(y, 90) if light else y <= np.percentile(y, 10)
    b, g, r = np.median(c[pick], 0)
    if max(b, g, r) - min(b, g, r) < 26 and (light and min(b, g, r) > 150 or not light and max(b, g, r) < 90):
        return "#ffffff" if light else "#000000"
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def read_small(im, m):
    """[(words, box in shares, how heavy the letters are)] for one mark, looked at enlarged."""
    c, x0, y0 = cut_out(im, m["box"], .8)
    k = min(6.0, max(1.0, 110 / max(1, m["box"][3] * im.shape[0])), 1500 / max(c.shape[:2]))
    big = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
    out, light = [], bright_ink(im, m)
    H, W = im.shape[:2]
    for r in text.ocr(big):
        a = [(v - 24) / k for v in r["box"]]
        y = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)[max(0, int(a[1])):int(a[3]) + 1, max(0, int(a[0])):int(a[2]) + 1]
        lo, hi = np.percentile(y, 8), np.percentile(y, 96)
        on = y > (lo + hi) / 2 if light else y < (lo + hi) / 2
        if not on.any() or hi - lo < 12:
            continue
        rows, cols = np.flatnonzero(on.mean(1) > .04), np.flatnonzero(on.any(0))
        if not len(rows):
            continue
        bx0, by0 = x0 + max(0, int(a[0])) + cols[0], y0 + max(0, int(a[1])) + rows[0]
        bw, bh = cols[-1] + 1 - cols[0], rows[-1] + 1 - rows[0]
        out.append((r["text"], [bx0 / W, by0 / H, bw / W, bh / H], float(on[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].mean())))
    return out


def crossed(im, m):
    c, _, _ = cut_out(im, m["box"])
    h, w = c.shape[:2]
    if min(h, w) < 5 or not .6 < w / h < 1.7:
        return False
    y = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1 if bright_ink(im, m) else -1)
    y = (y - y.min()) / max(np.ptp(y), 1)
    q = max(1, min(h, w) // 4)
    return min(y[h // 2 - 1:h // 2 + 2].max(0).mean(), y[:, w // 2 - 1:w // 2 + 2].max(1).mean()) > .55 and max(y[:q, :q].mean(), y[-q:, -q:].mean(), y[:q, -q:].mean(), y[-q:, :q].mean()) < .45


def add_words(plan, layers, said, box, weight, ink, span, reel):
    w, h = reel.w, reel.h
    font, size = text.fit_font([(said, (box[0] * w, box[1] * h, (box[0] + box[2]) * w, (box[1] + box[3]) * h), weight)], h)
    face = text.load_font(font, max(12, size * h))
    natural = face.getlength(said) / max(12, size * h) * size * h
    ink_height = (lambda b: b[3] - b[1])(face.getbbox(said))
    size *= min(2.0, max(.5, box[3] * h / max(ink_height * size * h / max(12, size * h), 1)))
    natural *= box[3] * h / max(ink_height * 1.0, 1) if size * h >= 12 else 1
    gap = (box[2] * w - natural) / max(len(said) - 1, 1) / max(size * h, 1)
    for n in layers:  # the same words, read twice over different stretches
        if n["kind"] == "text" and together(n["box"], box) > .5:
            w = plan["words"][n["words"]]
            if text._alike(w["reference"], said) >= .55:
                if span[1] - span[0] > n["span"][1] - n["span"][0]:
                    w["reference"] = said
                n["span"] = [min(n["span"][0], span[0]), max(n["span"][1], span[1])]
                w["start"], w["end"] = n["span"]
                return
    name = f"t{len(plan['words']) + 1}"
    plan["words"][name] = {"text": "", "reference": said, "start": span[0], "end": span[1]}
    layers.append({"kind": "text", "id": f"words_{name}", "words": name, "font": font, "size": round(float(size), 4), "color": ink, "align": "center",
                   **({"tracking": round(float(min(gap, 1.5)), 3)} if gap > .04 else {}), "box": [round(float(v), 5) for v in box], "span": span})


def grown(b, by=.004):
    return [b[0] - by, b[1] - by, b[2] + 2 * by, b[3] + 2 * by]


def together(a, b):
    """Overlap of two boxes as a share of the smaller."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)


# ---------- what the footage has to be ----------

def needs(plan, views):
    """What each place shows in the reference: how large a person is, how bright it is, what hour. Also the look of the whole, sorted by hour so like is matched with like."""
    names = [s for s in plan["slots"] if s in views and min(views[s].shape[:2]) >= 24]
    glance = lambda s: plan["slots"][s]["frames"] >= 4 or len(names) < 60  # nobody sees who is in a picture that lasts a tenth of a second
    names = [s for s in names if glance(s)] or names
    for s in names:
        v = views[s]
        k = max(1.0, 200 / min(v.shape[:2]))
        big = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else v
        f = footage.who(np.ascontiguousarray(big))
        plan["slots"][s]["shows"] = {"person": f["people"] > 0, "size": f["size"], "people": f["people"], "light": round(float(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).mean()) / 255, 3)}
    if not names:
        return
    vectors = np.concatenate([vision.describe([cv2.resize(views[s], (224, 224), interpolation=cv2.INTER_AREA) for s in names[i:i + 16]]) for i in range(0, len(names), 16)])
    hours = subject.light(vectors)
    vision.release()
    plan["look"] = {"all": grade.measure([views[s] for s in names])}
    for i, hour in enumerate(LIGHTS):
        some = [views[s] for s, h in zip(names, hours) if h == i]
        if len(some) >= 3:
            plan["look"][hour] = grade.measure(some)
    for s, h in zip(names, hours):
        if h >= 0:
            plan["slots"][s]["shows"]["hour"] = LIGHTS[h]


def style_of(plan, evidence):
    """What the edit is built from, in plain words, and whether it needs layers at all (an ordinary run of shots does not)."""
    out, most, grid = [], 0, Counter()
    for t in range(0, plan["frames"], max(1, plan["frames"] // 160)):
        boxes = set()
        scene.visit(plan, t, (1000, 1000), lambda n, u, m, own: boxes.add((round(m[0, 2]), round(m[1, 2]), round(own[0]), round(own[1]))))
        most = max(most, len(boxes))
        for b in boxes:
            grid[b[2] < 960 * evidence["canvas"][2] or b[3] < 960 * evidence["canvas"][3]] += 1
    nodes = [n for n, _ in scene.walk(plan)]
    if plan["parts"]:
        out.append("pictures that shrink into the next picture, one inside the other")
    elif most > 1 and grid[True] > .1 * sum(grid.values()):
        out.append(f"up to {most} pictures on screen at once")
    kinds = Counter(q["what"] for q in evidence["notes"])
    soft = kinds["window before a soft copy of itself"] + kinds["window before a soft picture"]
    if soft:
        out.append(f"{soft} time(s) a sharp picture in front of a softened one")
    if kinds["moving window"]:
        out.append(f"{kinds['moving window']} window(s) that move over the picture")
    if kinds["fill"]:
        out.append(f"{kinds['fill']} moment(s) where a shape is filled with one colour")
    if kinds["leaning card"]:
        out.append(f"{kinds['leaning card']} picture(s) lying at an angle over the others")
    if kinds["wipe"]:
        out.append(f"{kinds['wipe']} time(s) the next picture is uncovered by a circle or a border that passes over")
    if kinds["blend"]:
        out.append(f"{kinds['blend']} soft change(s) from one picture into the next")
    flips = sum(any(f["type"] == "matrix" for f in n.get("filters", ())) for n in nodes)
    if flips:
        out.append(f"{flips} moment(s) with changed colour, such as a negative, black and white or bleached flash")
    for key, said in (("shake", "shaking"), ("time", "frozen or speeding pictures")):
        if any(key in n for n in nodes if n["kind"] == "media" and not (key == "time" and n.get("time") == 0)):
            out.append(said)
    lines = sum(n["kind"] == "paint" and str(n.get("id", "")).startswith(("line", "cross")) for n in nodes)
    if lines:
        out.append(f"{lines} fixed line(s) or cross(es)")
    layered = bool(plan["parts"] or grid[True] > .1 * max(sum(grid.values()), 1) or kinds["moving window"] or soft or kinds["leaning card"] or kinds["wipe"] or kinds["fill"] >= 2 or lines >= 2)
    back = sum("same_as" in s for s in plan["slots"].values())
    if back:
        out.append(f"{back} picture(s) that come back later")
    return out, layered


# ---------- the user's clips into the places ----------

def asked(plan):
    """Per slot what the drawing will ask for (see sources.survey)."""
    return sources.survey(plan)


def trial(plan, seen):
    """The places of a recipe seen as a row of ordinary shots, so that footage.py can choose for them."""
    shots, effects = [], []
    for name in sorted(seen, key=lambda s: (seen[s]["first"], int(s[1:]) if s[1:].isdigit() else 0)):
        s, q = plan["slots"][name], seen[name]
        length = max(1, math.ceil(max(q["at"]) - min(min(q["at"]), 0)) + 1)
        shows = s.get("shows") or {}
        i = len(shots) + 1
        shots.append({"id": i, "slot": name, "start_frame": q["first"], "end_frame": q["first"] + length, "clip": s.get("clip"), "rejected": s.get("rejected", []),
                      "motion": s.get("motion") or {"label": "static", "zoom": 1.0, "energy": .1 if s.get("still") else .3, "pan_x": 0, "pan_y": 0},
                      "framing": {"person": shows.get("person", False), "size": shows.get("size", 0)} if shows else None,
                      **({"look": {"lab_mean": [100 * shows["light"], 0, 0]}} if shows else {})})
        if s.get("person"):
            effects.append({"type": "silhouette", "start_frame": q["first"], "end_frame": q["first"]})
    return {"kind": "edit", "output": plan["output"], "shots": shots, "effects": effects}


def crop_of(shape, clip, tight=1.0):
    r = clip["width"] / clip["height"]
    return min(1.0, shape / r) / tight, min(1.0, r / shape) / tight


def spot(clip, when):
    """What the index saw nearest to a moment of a clip."""
    return min(clip.get("seen") or [None], key=lambda s: abs(s["t"] - when) if s else 0)


def frame_up(slot, shape, size, clip, option, span):
    """Which part of a clip to keep in a window of another shape: people stay whole, heads above all. Returns (focus x, focus y, closer, how much of the person is lost)."""
    look = spot(clip, option["in"] + span / 2)
    fx, fy = (option["fx"], option["fy"]) if option["face"] else (.5, .5)
    tight, lost = 1.0, 0.0
    if look and look["people"]:
        fx, top = look["px"], look["py"] - look["size"] / 2
        # In a small window a small figure disappears, so move in, as far as the footage stays sharp.
        w, h = crop_of(shape, clip)
        room = clip["height"] * h / max(size[1], 1) * 1.15
        if size[1] < 700 and look["size"] < .5 and look["people"] <= 3:
            tight = min(1.7, max(1.0, .55 / max(look["size"], .1)), max(1.0, room))
        w, h = w / tight, h / tight
        fy = min(max(look["py"], h / 2), 1 - h / 2)
        if top < fy - h / 2 + .05 * h or look["size"] > h:  # keep the head, let the feet go
            fy = max(top - .07 * h, 0) + h / 2
        lost = max(0.0, look["size"] - h) / max(look["size"], .01)
        if option["face"] and look["size"] > .7:
            fx = option["fx"]
    return round(float(min(max(fx, 0), 1)), 3), round(float(min(max(fy, 0), 1)), 3), round(float(tight), 3), lost


def fill(plan, clips, topic=None, only=None):
    """Choose a moment of the user's clips for every empty place. Large and long places choose first. Returns warnings."""
    seen, warnings, reused = asked(plan), [], []
    by_path = {c["path"]: c for c in clips}
    story = footage.understand(clips, topic)
    if story:
        plan["subject"] = story["topic"]
    t = trial(plan, seen)
    hours = footage.story_light(t, story) if story else [None] * len(t["shots"])
    fps = float(fps_of(plan))
    W, H = plan["output"]["width"], plan["output"]["height"]
    copies = {s: plan["slots"][s]["same_as"] for s in seen if plan["slots"][s].get("same_as") in seen}
    empty = [i for i, s in enumerate(t["shots"]) if (only is None or s["slot"] in only) and not (s["clip"] or {}).get("path") and s["slot"] not in copies]
    weight = lambda i: sum(seen[t["shots"][i]["slot"]]["share"].values()) * (4 if plan["slots"][t["shots"][i]["slot"]].get("person") else 1)
    for i in sorted(empty, key=lambda i: (i != 0, -weight(i))):
        shot = t["shots"][i]
        name = shot["slot"]
        slot, q = plan["slots"][name], seen[name]
        shape = max(q["shapes"])
        size = (min(q["size"] * shape, 2 * W), min(q["size"], 2 * H))
        t["output"] = {**plan["output"], "width": max(2, round(size[0])), "height": max(2, round(size[1]))}
        want = {"story": story, "want_light": hours[i], "most": 30, "avoid": shot["rejected"]}
        mine = [c for c in clips if any(w.lower() in c["name"].lower() for w in slot["only"])] if slot.get("only") else clips
        found = footage.options(t, mine, i, **want)
        if not found:
            found = footage.options(t, mine, i, allow_reuse=True, **want)
            reused.append(name)
        if not found:
            raise cli.ToolError(f"No clip can fill place {name}", "Add more or longer clips.")
        length = (shot["end_frame"] - shot["start_frame"]) / fps
        best = None
        for o in found:
            clip = by_path[o["path"]]
            frame = frame_up(slot, shape, size, clip, o, length)
            look = spot(clip, o["in"] + length / 2)
            s = o["score"] - .6 * frame[3]
            if look and look["people"] and slot.get("keep_clear"):  # something will lie on this part of the picture
                x, y, w, h = slot["keep_clear"]
                fw, fh = crop_of(shape, clip, frame[2])
                px, py = (look["px"] - frame[0]) / fw + .5, (look["py"] - look["size"] * .35 - frame[1]) / fh + .5
                s -= .5 * (x - .03 < px < x + w + .03 and y - .03 < py < y + h + .03)
            s -= company(t, i, o, length, fps, story)
            near = [t["shots"][j]["clip"]["path"] for j in range(max(0, i - 8), min(len(t["shots"]), i + 9)) if j != i and t["shots"][j].get("clip")]
            s -= .3 * (o["path"] in near) + 3 * max(0, .4 - (o["quality"] or 0))  # good footage twice beats bad footage once
            if best is None or s > best[0]:
                best = (s, o, frame)
        _, o, frame = best
        put(slot, shot, clip := by_path[o["path"]], o, frame, story, length)
        if o["quality"] < .3 and sum(q["share"].values()) > .3 * fps:
            warnings.append(f"Place {name} uses weak footage (dark, blurry or shaky); nothing better was free.")
    for s, a in copies.items():
        if only is None or a in only:
            plan["slots"][s]["clip"] = copy.deepcopy(plan["slots"][a].get("clip"))
    if reused:
        warnings.append(f"{len(reused)} place(s) reuse footage ({', '.join(reused[:8])}): there is not enough of it for all of them.")
    return warnings


def company(t, i, option, length, fps, story):
    """How badly a moment sits beside what is on screen at the same time: the same clip twice, or two views that look alike."""
    me, worst = t["shots"][i], 0.0
    seen = lambda path, when: story["vectors"][path][np.abs(story["times"][path] - when).argmin()] if story and path in story["times"] else None
    mine = seen(option["path"], option["in"] + length / 2)
    for j, other in enumerate(t["shots"]):
        c = other.get("clip")
        if j == i or not c or other["start_frame"] >= me["end_frame"] + 4 or other["end_frame"] + 4 <= me["start_frame"]:
            continue
        if c["path"] == option["path"]:
            return 1.2
        theirs = seen(c["path"], c["in"] + (other["end_frame"] - other["start_frame"]) / fps / 2)
        if mine is not None and theirs is not None:
            worst = max(worst, .5 * float(np.clip((mine @ theirs - .8) / .15, 0, 1)))
    return worst


def put(slot, shot, clip, o, frame, story, length):
    slot["clip"] = shot["clip"] = {"path": o["path"], "in": o["in"], "speed": o["speed"], "focus_x": frame[0], "focus_y": frame[1], **({"crop": frame[2]} if frame[2] > 1 else {}), "quality": o["quality"]}
    if story and o["path"] in story["light"]:
        hour = int(story["light"][o["path"]][np.abs(story["times"][o["path"]] - o["in"] - length / 2).argmin()])
        if hour >= 0:
            slot["clip"]["hour"] = LIGHTS[hour]


# ---------- colour ----------

class Colour:
    """Gives each clip the reference's treatment. Each is measured as it will be seen, compared with reference pictures of the same hour, and half with our footage as a whole,
    so a dark forest stays darker than a beach."""

    def __init__(self, plan):
        self.plan, self.target = plan, plan.get("look") or {}
        self.strength = (plan.get("grade") or {}).get("strength", .7)

    def table(self, frames, clip):
        by = clip.get("grade_strength", self.strength)
        goal = self.target.get(clip.get("hour")) or self.target.get("all")
        lut = color_identity() if not by or not goal or "kinds" not in goal else grade.transfer(grade.measure(frames), goal, by)
        light = clip.get("lift", 0)
        if light:
            lut = np.clip(lut, 0, 1) ** (2.0 ** -light)
        return lut

    def __call__(self, slot, info, crop=None, folder=None):
        clip = self.plan["slots"][slot]["clip"]
        if isinstance(info, np.ndarray):  # a photo
            lut = self.table([info], clip)
            return apply(info, lut)
        if not self.strength and not clip.get("lift") and not clip.get("grade_strength"):
            return None
        k = 240 / max(info["width"] * crop[2], info["height"] * crop[3])
        length = min(self.plan["slots"][slot].get("frames", 30) / float(fps_of(self.plan)) * clip.get("speed", 1), max(.1, info["duration"] - clip["in"]))
        sample = list(media.read_frames(info, media.even(info["width"] * crop[2] * k), media.even(info["height"] * crop[3] * k), 3, start=max(0, clip["in"]), count=max(1, min(6, round(length * 3))), crop=crop, workdir=folder))
        if not sample:
            return None
        from . import color
        name = f"{slot}.cube"
        color.write_cube(Path(folder) / name, self.table(sample, clip))
        return name


def color_identity():
    from . import color
    return color.grid()


def apply(img, lut):
    """A .cube table on one picture."""
    n = round(len(lut) ** (1 / 3))
    t = lut.reshape(n, n, n, 3)
    f = img[..., ::-1].astype(np.float32) / 255 * (n - 1)
    i = np.minimum(f.astype(int), n - 2)
    d = f - i
    out = 0
    for k in range(8):
        r, g, b = k & 1, k >> 1 & 1, k >> 2 & 1
        w = np.abs(1 - r - d[..., 0]) * np.abs(1 - g - d[..., 1]) * np.abs(1 - b - d[..., 2])
        out = out + w[..., None] * t[i[..., 2] + b, i[..., 1] + g, i[..., 0] + r]
    return np.clip(out[..., ::-1] * 255 + .5, 0, 255).astype(np.uint8)


# ---------- sound ----------

def soundtrack(plan, need, wav, rate=48000):
    """The clips' own sound (the picture that fills most of the screen is heard), or a track the user asked for with the clips quietly under it. Returns warnings."""
    out, fps = plan["output"], float(fps_of(plan))
    n = round(plan["frames"] / fps * rate)
    mix = np.zeros((n, 2), np.float32)
    under = 1.0 if out["audio"] == "clips" else out.get("under", 0)
    if under:
        owner = []
        for t in range(plan["frames"]):
            best = max(((q["share"].get(t, 0), s) for s, q in need.items() if q["share"].get(t, 0) > .12), default=(0, None))[1]
            owner.append(best if best is None or not plan["slots"][best].get("mute") else None)
        a, ramp = 0, int(.02 * rate)
        for t in range(1, plan["frames"] + 1):
            if t < plan["frames"] and owner[t] == owner[a]:
                continue
            s, i, j = owner[a], round(a / fps * rate), round(t / fps * rate)
            clip = plan["slots"][s]["clip"] if s else None
            if clip and Path(clip["path"]).suffix.lower() not in sources.STILLS and media.probe(clip["path"])["has_audio"]:
                speed = clip.get("speed", 1.0)
                at = clip["in"] + (a - need[s]["first"]) / fps * speed
                piece = media.read_audio(clip["path"], max(0, at), (j - i) / rate * speed, rate, 2, speed)[:j - i].copy()
                k = min(ramp, len(piece) // 2)
                if k:
                    piece[:k] *= np.linspace(0, 1, k)[:, None]
                    piece[-k:] *= np.linspace(1, 0, k)[:, None]
                mix[i:i + len(piece)] += under * piece
            a = t
    warnings = []
    if out["audio"] == "track":
        tr = out.get("track") or {}
        if not tr.get("path") or not Path(tr["path"]).exists():
            raise cli.ToolError("The sound file for this edit is missing", "Choose it again, or make the edit silent.")
        y = media.read_audio(tr["path"], tr.get("from", 0), n / rate, rate, 2).copy()[:n]
        if len(y) < n - .05 * rate:  # let it ring out instead of stopping dead
            tail, fade = np.zeros((n, 2), np.float32), int(min(.25 * rate, len(y) // 4))
            y[-fade:] *= np.linspace(1, 0, fade)[:, None] ** .5
            tail[:len(y)] = y
            for k in range(1, 9):
                d = int(.31 * rate * k)
                src = y[-int(.5 * rate):] * .5 ** k
                at = len(y) - len(src) + d
                if at < n:
                    tail[at:at + len(src)] += src[:n - at]
            y = tail
        mix[:len(y)] += y
        fade = int(.02 * rate)
        mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
        warnings.append("This version carries a soundtrack. Instagram and TikTok may mute a post over music they do not recognise as licensed; the safest way is still to add the sound inside the app.")
        level = loudness(mix, rate)
        if level is not None:
            mix *= 10 ** ((out.get("loudness", -14) - level) / 20)
    top = .87
    peak = np.abs(mix).max() if len(mix) else 0
    if peak > top:  # hold back only the peaks
        gain = np.minimum(1, top / np.maximum(np.abs(mix).max(1), 1e-6))
        w = int(.004 * rate) | 1
        low = -cv2.dilate(-gain[None].astype(np.float32), np.ones((1, w), np.uint8))[0]
        mix *= np.minimum(cv2.blur(low[None], (w, 1))[0], gain)[:, None]
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.clip(mix, -1, 1) * 32767).astype("<i2").tobytes())
    return warnings


def loudness(y, rate):
    """Integrated loudness (ITU-R BS.1770), in LUFS, or None for silence."""
    from scipy.signal import lfilter
    b, a = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]
    z = lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], lfilter(b, a, y, axis=0), axis=0)
    size, hop = int(.4 * rate), int(.1 * rate)
    p = np.array([(z[i:i + size] ** 2).mean(0).sum() for i in range(0, max(1, len(z) - size), hop)])
    loud = -.691 + 10 * np.log10(np.maximum(p, 1e-12))
    if not (loud > -70).any():
        return None
    gate = -.691 + 10 * np.log10(p[loud > -70].mean()) - 10
    return float(-.691 + 10 * np.log10(p[(loud > -70) & (loud > gate)].mean()))


# ---------- the video ----------

def reshape(plan, width, height):
    """Another output shape. Windows keep their share of the screen; lettering, lines and borders keep their size against its short side."""
    out = plan["output"]
    k = (min(width, height) / height) / (min(out["width"], out["height"]) / out["height"])
    out.update(width=width, height=height)
    if abs(k - 1) < 1e-6:
        return

    def times(v):
        return {**v, "keys": [[q[0], round(q[1] * k, 5), *q[2:]] for q in v["keys"]]} if scene.moving(v) else round(v * k, 5)
    for n, home in scene.walk(plan):
        if n["kind"] == "text" and "size" in n:
            n["size"] = times(n["size"])
        for key in ("stroke",):
            if key in n:
                n[key] = times(n[key])
        for part, keys in (("border", ("width",)), ("shadow", ("blur",))):
            for q in keys:
                if q in (n.get(part) or {}):
                    n[part][q] = times(n[part][q])


def render(plan, path, workdir, draft=False, threads=2, frames=None):
    """Draw a filled recipe into a video file. Returns warnings."""
    out, workdir = plan["output"], Path(workdir)
    cli.log("  preparing your clips...")
    shown = {s for n, _ in scene.walk(plan) if n["kind"] == "text" for s in [n["words"]]}
    warnings = [f"Text {k} has no words yet, so it was left out." for k in sorted(shown) if not (plan["words"][k].get("text") or "").strip()]
    f = sources.Footage(plan, workdir / "clips", Colour(plan), workers=2)
    try:
        warnings += f.warnings
        wav = None
        if out.get("audio", "none") != "none":
            wav = workdir / "sound.wav"
            warnings += soundtrack(plan, f.need, wav)
        painters = [compose.Painter(plan, f) for _ in range(threads)]
        todo = range(plan["frames"]) if frames is None else frames
        with media.Writer(path, out["width"], out["height"], fps_of(plan), wav=wav, draft=draft) as sink, ThreadPoolExecutor(threads) as pool:
            waiting = deque()
            for i, t in enumerate(todo):
                waiting.append(pool.submit(painters[i % threads].frame, t) if threads == 1 else pool.submit(_turn, painters, i % threads, t))
                if len(waiting) >= threads:
                    sink.write(waiting.popleft().result())
                if i % 150 == 149:
                    cli.log(f"  {i + 1}/{len(todo)} frames")
            while waiting:
                sink.write(waiting.popleft().result())
    finally:
        f.close()
    return warnings


def _turn(painters, i, t):
    return painters[i].frame(t)


def stills(plan, times, workdir):
    """Finished frames at the given times, without making a video."""
    f = sources.Footage(plan, Path(workdir) / "clips", Colour(plan), workers=2)
    try:
        p = compose.Painter(plan, f)
        return [p.frame(t) for t in times]
    finally:
        f.close()


# ---------- styles kept for later ----------

def styles_dir():
    return Path(os.environ.get("REELMATCH_STYLES", Path.home() / ".reelmatch" / "styles"))


def bare(plan):
    """A recipe without anything of the reference's own: no words, names, file paths or clips. Only how it is put together."""
    p = copy.deepcopy(plan)
    for key in ("reference", "subject", "note", "parent", "version", "evidence", "story"):
        p.pop(key, None)
    p["kind"] = "pattern"
    p["output"] = {k: p["output"][k] for k in ("width", "height", "fps")} | {"audio": "none"}
    for s in p["slots"].values():
        s.pop("clip", None), s.pop("rejected", None), s.pop("mute", None)
    for i, w in enumerate(p["words"].values(), 1):
        said = w.get("reference") or w.get("text") or ""
        w["about"] = f"about {max(1, len(said.split()))} word(s), {len(said)} letters"
        w["text"] = ""
        w.pop("reference", None)
    for n, _ in scene.walk(p):
        n.pop("note", None)
    return p


def save_style(plan, name, about=""):
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,60}", name or ""):
        raise cli.ToolError(f"Style name {name!r} won't work", "Use letters, numbers, spaces, - and _.")
    p = bare(plan)
    p["style"] = {"name": name, "about": about}
    scene.validate(p)
    styles_dir().mkdir(parents=True, exist_ok=True)
    write_json(styles_dir() / f"{name}.json", p)
    return styles_dir() / f"{name}.json"


def styles():
    d = styles_dir()
    return [{"name": p.stem, **{k: v for k, v in (read_json(p).get("style") or {}).items() if k == "about"}} for p in sorted(d.glob("*.json"))] if d.is_dir() else []


def load_style(name):
    p = styles_dir() / f"{Path(name).name}.json"
    if not p.exists():
        raise cli.ToolError(f"There is no saved style called {name!r}", "Saved: " + (", ".join(s["name"] for s in styles()) or "none yet"))
    plan = read_json(p)
    scene.validate(plan)
    return plan


# ---------- an honest account ----------

def account(plan, pattern=None):
    """What was copied, what only comes close and what is missing, in plain words."""
    ev = (pattern or plan).get("evidence") or {}
    copied, near, missing = [], [], []
    slots = plan["slots"]
    copied.append(f"the timing: {len(slots)} pictures over {plan['frames'] / float(fps_of(plan)):.1f} seconds, each arriving on the reference's own frame")
    copied += ev.get("style", [])
    score = ev.get("rebuild") or {}
    if score:
        u, c = score.get("understood"), score.get("changes_understood")
        line = f"rebuilding the reference from this recipe explains {u:.0%} of it" + (f" and {c:.0%} of its sudden changes" if c is not None else "")
        (copied if u >= .95 and (c is None or c >= .9) else near).append(line)
        missing += [f"something at {w['at']} s is not explained by the recipe" for w in score.get("worst", [])[:4] if w.get("share", 0) > .1]
    if plan.get("look"):
        near.append("the colour: brightness, tints and each kind of colour are moved toward the reference, skin least")
    if plan.get("graphs"):
        near.append(f"{len(plan['graphs'])} effect(s) written specially for this edit")
    if ev.get("unknown_marks"):
        missing.append(f"{len(ev['unknown_marks'])} small sign(s) fixed on the screen that could not be read")
    empty = [k for k, w in plan["words"].items() if not (w.get("text") or "").strip()]
    if empty:
        missing.append(f"{len(empty)} piece(s) of text that have no words of yours yet")
    if plan["output"].get("audio", "none") != "track":
        missing.append("the music, which is left for you to add in the app")
    copied, near, missing = (list(dict.fromkeys(x)) for x in (copied, near, missing))
    return {"copied": copied, "approximated": near + ev.get("approximated", []), "not_copied": missing + ev.get("not_copied", [])}


def summary(plan):
    need = asked(plan)
    fps = float(fps_of(plan))
    rows = []
    for s in sorted(need, key=lambda s: need[s]["first"]):
        c = plan["slots"][s].get("clip") or {}
        rows.append({"place": s, "at": round(need[s]["first"] / fps, 2), "seconds": round(len(need[s]["share"]) / fps, 2), "of_screen": round(max(need[s]["share"].values(), default=0), 2),
                     "clip": Path(c.get("path", "?").replace("\\", "/")).name, "from": round(c.get("in", 0), 2), "quality": c.get("quality"), **({"again": plan["slots"][s]["same_as"]} if "same_as" in plan["slots"][s] else {})})
    return rows


def tidy(folder):
    shutil.rmtree(folder, ignore_errors=True)
