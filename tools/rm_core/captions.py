"""Two kinds of designed text in a reference: a big title set into the scene, and captions that arrive word by word."""
import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from . import detect, text

FACES = ["heavy", "condensed", "bold", "grotesk", "medium", "serif"]


def fit_letters(words, font, ink):
    """Lay the letters of `words` over an ink mask, each nudged sideways to where it fits: one mask per letter.

    Letter spacing differs from font to font, and part of a letter may be hidden, so letters are placed one at a time.
    """
    ys, xs = np.flatnonzero(ink.mean(1) > .04), np.flatnonzero(ink.mean(0) > .04)
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    f = text.load_font(font, 200)
    a, b, c, d = f.getbbox(words)
    sy, sx = (y1 - y0) / max(1, d - b), (x1 - x0) / max(1, c - a)
    H, W = ink.shape
    reach = int(.22 * (y1 - y0))
    padded = np.pad(ink, ((0, 0), (reach + W, reach + W)))
    out = []
    for i, ch in enumerate(words):
        if ch.isspace():
            continue
        l, t, r, u = f.getbbox(ch)
        if r <= l or u <= t:
            continue
        im = Image.new("L", (r - l, u - t), 0)
        ImageDraw.Draw(im).text((-l, -t), ch, font=f, fill=255)
        w, h = max(2, round((r - l) * sx)), max(2, round((u - t) * sy))
        g = cv2.resize(np.asarray(im), (w, h), interpolation=cv2.INTER_AREA) > 127
        at, top = x0 + round((f.getlength(words[:i]) + l - a) * sx), y0 + round((t - b) * sy)
        top = min(max(0, top), H - 1)
        g = g[:H - top]

        def match(dx):
            part = padded[top:top + g.shape[0], W + reach + at + dx:W + reach + at + dx + w]
            return (part & g).sum() - .5 * (part & ~g).sum() if part.shape == g.shape else -1e9
        dx = max(range(-reach, reach + 1), key=lambda v: (match(v), -abs(v)))
        full = np.zeros((H, W + 2 * (reach + W)), bool)
        full[top:top + g.shape[0], W + reach + at + dx:W + reach + at + dx + w] = g
        out.append(full[:, W + reach:W + reach + W])
    return out


def best_face(words, ink, faces):
    """Bundled font whose letters cover an ink mask best: (font, agreement 0..1)."""
    if not ink.any():
        return faces[0], 0.0
    ys, xs = np.flatnonzero(ink.mean(1) > .04), np.flatnonzero(ink.mean(0) > .04)
    aspect = (xs[-1] - xs[0] + 1) / (ys[-1] - ys[0] + 1)
    scored = []
    for name in faces:
        a, b, c, d = text.load_font(name, 200).getbbox(words)
        g = np.any(fit_letters(words, name, ink), 0)
        stretch = abs(np.log(aspect / max((c - a) / max(d - b, 1), .01)))
        scored.append((float((g & ink).sum() / max(1, (g | ink).sum()) - .35 * min(1, stretch)), name))
    top = max(scored)
    return top[1], top[0]


# ---------- a title inside the scene ----------

def find_title(frames, texts, shots, sig):
    """The big title, if the reference has one: where it is, how it arrives, what passes in front of it, the small line above it.

    Returns (title, ids of the text entries it is made of) or (None, []).
    """
    H, W = frames[0].shape[:2]
    fps = sig["fps"]
    big = [t for t in texts if t["h"] > .085 and t["w"] > .25 and t["end_frame"] - t["start_frame"] > .8 * fps and sum(c.isalpha() for c in t["reference_text"]) >= 2]
    if not big:
        return None, []
    t = max(big, key=lambda t: t["h"] * t["w"] * min(3 * fps, t["end_frame"] - t["start_frame"]))
    a, b, colour = t["start_frame"], t["end_frame"], np.float32(ImageColor.getrgb(t["color"])[::-1])
    x0, x1 = int(max(0, (t["x"] - t["w"] / 2 - .03) * W)), int(min(W, (t["x"] + t["w"] / 2 + .03) * W))
    y0, y1 = int(max(0, (t["y"] - t["h"] / 2 - .03) * H)), int(min(H, (t["y"] + t["h"] / 2 + .03) * H))
    look = lambda k: np.abs(frames[k][y0:y1, x0:x1].astype(np.float32) - colour).max(2) < 45
    marks = np.unique(np.linspace(a, b - 1, 24).astype(int))
    seen = np.stack([look(k) for k in marks])
    ink = seen.mean(0) > .35
    if ink.mean() < .05:
        return None, []
    words = " ".join(t["reference_text"].split())
    face, fit = best_face(words, ink, FACES)
    # What hides it: letters missing for good (a tree in front) and letters that go missing for a while (someone walking past).
    ys = np.flatnonzero(ink.mean(1) > .04)
    k = max(3, int(.07 * (ys[-1] - ys[0]))) | 1
    fixed = max(cv2.morphologyEx((g & ~ink).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).sum() / g.sum() for g in fit_letters(words, face, ink))
    lost = [1 - (s & ink).sum() / ink.sum() for s in seen]
    white = np.stack([(frames[m][y0:y1, x0:x1].min(2) > 195) & ink for m in marks]).sum((1, 2)) / ink.sum()
    passing = float(np.percentile([l - f for l, f in zip(lost, white) if f < .04] or [0], 95))
    title = {"type": "title", "id": "title", "text": "", "reference_text": words, "start_frame": int(a), "end_frame": int(b), "x": t["x"], "y": t["y"], "w": t["w"], "h": t["h"],
             "size": t["size"], "font": face, "font_match": round(fit, 3), "color": t["color"],
             "behind": bool(fixed > .08 or passing > .03), "hidden_always": round(float(fixed), 3), "hidden_passing": round(passing, 3)}
    title.update(_entrance(frames, t, shots, colour, ink, (x0, y0, x1, y1)))
    if not title["behind"] and title["entrance"] not in ("drop", "rise"):
        return None, []  # large, but simply laid on top: an ordinary caption
    title["anchor"] = _anchor(sig, t, seen)
    used = [t["id"]]
    small = [s for s in texts if s is not t and s["h"] < .5 * t["h"] and s["start_frame"] < b and s["end_frame"] > a and abs(s["x"] - t["x"]) < t["w"] / 2
             and t["h"] / 2 - .03 < abs(s["y"] - t["y"]) < t["h"] / 2 + .1]
    small = small or _look_closer(frames, title)
    if small:
        used += [s["id"] for s in small if s.get("id")]
        title["subline"] = _subline(frames, small, title)
    title["start_frame"] = title.pop("arrives")
    return title, used


def _entrance(frames, t, shots, colour, ink, box):
    """Frames before the title settles, in which its colour is already somewhere above or below, smeared by its own speed."""
    H = frames[0].shape[0]
    a = t["start_frame"]
    first = max(s["start_frame"] for s in shots if s["start_frame"] <= a)
    clean = max(first, a - 8)
    x0, y0, x1, _ = box
    was = np.abs(frames[clean][:, x0:x1].astype(np.float32) - colour).max(2)

    def pull(k):
        now = np.abs(frames[k][:, x0:x1].astype(np.float32) - colour).max(2)
        p = np.clip(1 - now / np.maximum(was, 1), 0, 1) * (was > 60)
        return np.where(p > .25, p, 0)
    settled = pull(a)
    level = lambda p: float((p.sum(1) * np.arange(H)).sum() / max(p.sum(), 1e-6))
    path, k = [], a - 1
    while k > clean and pull(k).sum() > .35 * settled.sum():
        path.insert(0, round((level(pull(k)) - level(settled)) / H, 4))
        k -= 1
    if not path:
        return {"arrives": int(a), "entrance": "none" if a > first + 1 else "present", "settle_frames": 0}
    return {"arrives": int(a - len(path)), "entrance": "drop" if path[0] < -.02 else "rise" if path[0] > .02 else "fade", "settle_frames": len(path), "path": path}


def _anchor(sig, t, seen):
    """"screen" if the title holds still while the camera moves, "scene" if it moves along, "unknown" if the camera is still."""
    h, w = sig["greys"].shape[1:]
    mask = np.full((h, w), 255, np.uint8)
    mask[int(max(0, (t["y"] - t["h"] / 2 - .1) * h)):int((t["y"] + t["h"] / 2 + .04) * h)] = 0
    m = detect.shot_motion(sig, t["start_frame"], t["end_frame"], mask)
    camera = float(np.hypot(m["pan_x"], m["pan_y"]))
    if camera < .012:
        return {"to": "unknown", "camera_moved": round(camera, 4)}
    third = max(1, len(seen) // 3)
    a, b = seen[:third].mean(0).astype(np.float32), seen[-third:].mean(0).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    own = float(np.hypot(dx, dy)) / w * (w / sig_width(sig))
    return {"to": "scene" if own > .4 * camera else "screen", "camera_moved": round(camera, 4), "title_moved": round(own, 4)}


def sig_width(sig):
    return sig["greys"].shape[2]


def _look_closer(frames, title):
    """Thin handwriting by a big title often escapes a reading of the whole frame. Read enlarged strips just above and below."""
    H, W = frames[0].shape[:2]
    a, b, x0, x1 = title["arrives"], title["end_frame"], int((title["x"] - title["w"] / 2) * W), int((title["x"] + title["w"] / 2) * W)
    x0, x1 = max(0, x0), min(W, x1)
    for side in (-1, 1):
        edge = title["y"] + side * title["h"] / 2
        y0, y1 = sorted((int((edge - side * .012) * H), int((edge + side * .1) * H)))
        y0, y1 = max(0, y0), min(H, y1)
        if y1 - y0 < .04 * H:
            continue

        def read(k, zoom=960 / max(1, x1 - x0)):
            strip = cv2.resize(frames[k][y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            strip = cv2.copyMakeBorder(strip, 60, 60, 0, 0, cv2.BORDER_REPLICATE)
            found = [r for r in text.ocr(strip) if sum(c.isalpha() for c in r["text"]) >= 2 and r["box"][3] - r["box"][1] < .9 * (strip.shape[0] - 120)]
            return " ".join(r["text"] for r in sorted(found, key=lambda r: r["box"][0])), [[v / zoom for v in r["box"]] for r in found], sum(r["score"] for r in found)
        views = [v for v in (read(int(a + (b - a) * u)) for u in (.3, .45, .6, .75)) if v[0]]
        agree = [v for v in views if sum(text._alike(v[0], o[0]) > .55 for o in views) >= 3]
        if not agree or a > 1 and text._alike(read(a - 1)[0], agree[0][0]) > .55:  # there before the title: part of the scene
            continue
        words, boxes, _ = max(agree, key=lambda v: v[2])
        left, right = min(c[0] for c in boxes) + x0, max(c[2] for c in boxes) + x0
        low, high = min(c[1] for c in boxes), max(c[3] for c in boxes)
        middle = y0 + (low + high) / 2 - 60 * (x1 - x0) / 960
        return [{"reference_text": words, "x": (left + right) / 2 / W, "w": (right - left) / W, "y": middle / H, "h": (high - low) / H, "start_frame": a, "end_frame": b}]
    return []


def _subline(frames, parts, title):
    H, W = frames[0].shape[:2]
    x0, x1 = min(p["x"] - p["w"] / 2 for p in parts), max(p["x"] + p["w"] / 2 for p in parts)
    y = float(np.median([p["y"] for p in parts]))
    top = title["y"] - title["h"] / 2
    above = y < title["y"]
    a, b = min(p["start_frame"] for p in parts), max(p["end_frame"] for p in parts)
    # Thin letters: the reading gives the place, their brightest (or darkest) pixels give the colour.
    m = (a + b) // 2
    edge = title["y"] + (-1 if above else 1) * title["h"] / 2
    ya, yb = sorted((int((edge + (.012 if above else -.012)) * H), int((edge + (-.09 if above else .09)) * H)))
    xa, xb = int((title["x"] - title["w"] / 2) * W), int((title["x"] + title["w"] / 2) * W)
    core = frames[m][ya:yb, int(x0 * W):int(x1 * W) + 1]
    grey = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # wider than a pen stroke, so only strokes stand out
    bright, dark = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, disc), cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, disc)
    strokes = bright if np.percentile(bright, 97) >= np.percentile(dark, 97) else dark
    c = np.median(core[strokes >= np.percentile(strokes, 98)].astype(np.float32), 0)
    blank = frames[max(0, title["arrives"] - 1)][ya:yb, xa:xb]
    ink = lambda k: (np.abs(frames[k][ya:yb, xa:xb] - c).max(2) < 45) & (cv2.absdiff(frames[k][ya:yb, xa:xb], blank).max(2) > 25)
    full = ink(m)
    while a > title["start_frame"] and ink(a - 1).sum() > .3 * full.sum():
        a -= 1
    rows = np.flatnonzero(full.sum(1) > .2 * max(1, full.sum(1).max()))
    y = (ya + (rows[0] + rows[-1]) / 2) / H if len(rows) else y
    if c.min() > 165:
        c = np.full(3, max(c.max(), 240.0))
    b_, g_, r_ = (int(v) for v in c)
    return {"text": "", "reference_text": " ".join(p["reference_text"].replace("\n", " ") for p in sorted(parts, key=lambda p: p["x"])), "font": "hand",
            "color": f"#{r_:02x}{g_:02x}{b_:02x}", "above": bool(above), "start_frame": int(max(a, title["start_frame"])), "fade_frames": 3,
            "gap": round(float(np.clip(abs(y - title["y"]) - title["h"] / 2, .012, .06)), 4), "size": .06}


# ---------- word by word ----------

def looks_wordy(texts, n, fps):
    """Short, frequently changing captions for a good part of the video."""
    short = [t for t in texts if t["end_frame"] - t["start_frame"] < .9 * fps]
    return len(short) >= 5 and sum(t["end_frame"] - t["start_frame"] for t in short) > .25 * n


def find_words(frames, info, cuts, fps, most=260):
    """Captions that arrive word by word: every word with its own first and last frame, place and style."""
    n = len(frames)
    step = max(1, round(fps / 12), int(np.ceil(n / most)))
    H, W = frames[0].shape[:2]
    marks = list(range(step // 2, n, step))
    live, words, reads = [], [], {}
    for k, m in enumerate(marks):
        got = [r for r in text.ocr(frames[m]) if _is_caption_ink(frames[m], r["box"]) and not (r["tilt"] > 3 and r["lean"] > 4.5)]
        reads[m] = got
        for line in live:
            line["seen"] = False
        for r in got:
            x0, y0, x1, y1 = r["box"]
            for line in live:
                lx0, ly0, lx1, ly1 = line["box"]
                near = abs((y0 + y1) - (ly0 + ly1)) / 2 < .02 * H and (abs(x0 - lx0) < .02 * W or abs((x0 + x1) - (lx0 + lx1)) / 2 < .025 * W)
                old, new = _bare(line["text"]), _bare(r["text"])
                if not near or line["seen"] or text._alike(new[:len(old)], old) < .7:
                    continue
                if len(new) > len(old) + 1:  # the line grew: the rest is new words
                    extra = r["text"][len(line["text"]):].strip() if r["text"].lower().startswith(line["text"].lower()) else r["text"].replace(" ", "")[len(old):]
                    line["words"] += [{"text": w, "k": k} for w in extra.split() or [extra]]
                    line["text"], line["box"] = r["text"], r["box"]
                line["seen"], line["last"] = True, k
                break
            else:
                live.append({"text": r["text"], "box": r["box"], "seen": True, "last": k, "words": [{"text": w, "k": k} for w in r["text"].split()]})
        gone = [line for line in live if k - line["last"] >= 2]
        live = [line for line in live if k - line["last"] < 2]
        words += _finish(gone, marks, step, frames, H, W)
    words += _finish(live, marks, step, frames, H, W)
    words.sort(key=lambda w: (w["start_frame"], w["y"], w["x"]))
    if len(words) < 4:
        return None
    for i, w in enumerate(words, 1):
        w["id"] = f"w{i}"
    fonts = [w["font"] for w in words]
    return {"type": "word_captions", "id": "words", "start_frame": min(w["start_frame"] for w in words), "end_frame": max(w["end_frame"] for w in words),
            "words": words, "script_words": fonts.count("script"), "fade_frames": 2}


def _bare(s):
    return "".join(c for c in s.lower() if c.isalnum())


def _is_caption_ink(f, box):
    """Captions of this kind are near-white (or near-black) and flat; signs in the scene are lit and coloured."""
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = f[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
    if crop.size < 60:
        return False
    white = (crop.min(2) > 205) & (np.ptp(crop, axis=2) < 26)
    share = white.mean()
    return bool(.035 < share < .62)


def _finish(lines, marks, step, frames, H, W):
    out = []
    for line in lines:
        x0, y0, x1, y1 = (int(v) for v in line["box"])
        total = sum(len(w["text"]) + 1 for w in line["words"]) - 1
        at = 0
        last = marks[line["last"]]
        ink = lambda k, a, b: (frames[k][max(0, y0):y1 + 1, max(0, a):b + 1].min(2) > 195)
        end = last + 1
        whole = ink(last, x0, x1)
        while end < min(len(frames), last + 2 * step + 1) and _same(ink(end, x0, x1), whole):
            end += 1
        for w in line["words"]:
            a, b = x0 + (x1 - x0) * at / total, x0 + (x1 - x0) * (at + len(w["text"])) / total
            at += len(w["text"]) + 1
            f = marks[w["k"]]
            settled = ink(min(f + step, last), int(a), int(b))
            start = f
            faint = lambda k: _same(frames[k][max(0, y0):y1 + 1, max(0, int(a)):int(b) + 1].min(2) > 150, settled, .55)
            while start > max(0, f - step) and faint(start - 1):
                start -= 1
            best = settled if settled.any() else whole
            face = "script" if _thin(best) else "grotesk"
            out.append({"text": "", "reference_text": w["text"], "start_frame": int(start), "end_frame": int(end), "x": round((a + b) / 2 / W, 4), "y": round((y0 + y1) / 2 / H, 4),
                        "w": round((b - a) / W, 4), "h": round((y1 - y0) / H, 4), "font": face, "color": "#ffffff", "size": round((y1 - y0) / H * (1.5 if face == "script" else 1.05), 4)})
    return out


def _thin(ink):
    """Script letters are tall with hairline strokes; bold captions are not."""
    if ink.sum() < 20:
        return False
    d = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = d[(d >= cv2.dilate(d, np.ones((3, 3), np.uint8))) & ink]
    ys = np.flatnonzero(ink.any(1))
    return bool(2 * np.median(ridge) < .085 * (ys[-1] - ys[0] + 1))


def _same(a, b, floor=.6):
    return (a & b).sum() > floor * max(1, b.sum()) and b.any()
