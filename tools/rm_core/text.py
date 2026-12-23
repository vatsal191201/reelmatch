"""On-screen text: find it in the reference, time it to the frame, draw our own."""
import functools
from difflib import SequenceMatcher

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import media
from .plan import ROOT

FONTS = {"bold": "Poppins-Bold.ttf", "medium": "Poppins-Medium.ttf", "condensed": "Anton-Regular.ttf",
         "serif": "DMSerifDisplay-Regular.ttf", "heavy": "LibreFranklin-Black.ttf", "grotesk": "InterTight-Bold.ttf",
         "script": "PinyonScript-Regular.ttf", "hand": "LaBelleAurore.ttf"}


# ---------- reading ----------

@functools.cache
def _engine():
    import logging
    from rapidocr import RapidOCR
    # No upscaling and no upside-down check: reels are large and upright, and this halves the time.
    e = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                         "Det.limit_type": "max", "Det.limit_side_len": 960})
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return e


def ocr(frame):
    """[{text, score, box:(x0,y0,x1,y1)}] in pixels, tiny or doubtful reads dropped."""
    r = _engine()(frame)
    if r.boxes is None:
        return []
    out = []
    for box, txt, score in zip(r.boxes, r.txts, r.scores):
        x0, y0, x1, y1 = box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max()
        txt = txt.strip()
        if score >= 0.7 and sum(c.isalnum() for c in txt) >= 2 and (y1 - y0) > 0.012 * frame.shape[0]:
            lean = abs(float(box[1][1] - box[0][1]))
            tilt = float(np.degrees(np.arctan2(lean, box[1][0] - box[0][0])))
            out.append({"text": txt, "score": float(score), "box": tuple(float(v) for v in (x0, y0, x1, y1)), "tilt": tilt, "lean": lean})
    return out


def _alike(a, b):
    return SequenceMatcher(None, a.lower().replace(" ", ""), b.lower().replace(" ", "")).ratio()


class Frames:
    """All frames of a proxy, kept as JPEG: a minute of video fits in ~150 MB instead of ~3 GB."""

    def __init__(self, info):
        self.data = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                     for f in media.read_frames(info, media.even(info["width"]), media.even(info["height"]), info["fps"])]
        self.get = functools.lru_cache(maxsize=48)(lambda i: cv2.imdecode(self.data[i], cv2.IMREAD_COLOR))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.get(i)


def find_texts(info, cuts, per_second=3, max_samples=150, frames=None, signs=None):
    """Text events on a proxy, with first/last frame, style and position.

    Writing that belongs to the scene (shop signs, labels) is left out; pass a list as `signs` to collect it.
    """
    fps = float(media.Fraction(info["fps"]))
    frames = frames or Frames(info)
    n = len(frames)
    step = max(1, round(fps / per_second), int(np.ceil(n / max_samples)))
    # Regular samples, plus one in the middle of any shot they would miss.
    marks = set(range(step // 2, n, step))
    edges = [0, *cuts, n]
    marks |= {(a + b) // 2 for a, b in zip(edges, edges[1:]) if not any(a <= m < b for m in marks)}
    marks = sorted(marks)
    live, done = [], []
    for k, m in enumerate(marks):
        for r in ocr(frames[m]):
            cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
            for e in live:
                if k - e["ks"][-1] <= 2 and k != e["ks"][-1] and _alike(e["reads"][-1]["text"], r["text"]) >= 0.8 \
                        and abs(cx - e["cx"]) < 0.06 * info["width"] and abs(cy - e["cy"]) < 0.03 * info["height"]:
                    e["ks"].append(k)
                    e["reads"].append(r)
                    e["cx"], e["cy"] = cx, cy
                    break
            else:
                live.append({"ks": [k], "reads": [r], "cx": cx, "cy": cy})
        done += [e for e in live if k - e["ks"][-1] > 2]
        live = [e for e in live if k - e["ks"][-1] <= 2]
    events = [x for x in (_time_event(e, marks, frames) for e in done + live) if x]
    events = _rejoin(events, info, fps)
    real = [e for e in events if not is_sign(e, [0, *cuts, n], info["width"], fps, _siblings(e, events, [0, *cuts, n], info["height"]))]
    real = [e for e in real if not _odd_one(e, real, [0, *cuts, n], info["height"])]
    if signs is not None:
        signs += [e for e in events if not any(e is r for r in real)]
    return _group_lines(real, info)


def is_sign(e, edges, width, fps=30, siblings=0):
    """Writing that is part of the filmed scene rather than laid over it.

    Added captions are one flat colour, level, and keep still. Signs are lit unevenly, seen at an angle or slide with the camera,
    and they come and go exactly with their shot.
    """
    if e["slip"] > .015 * width or e["tilt"] > 3 and e["lean"] > 4.5:
        return True
    a = max(c for c in edges[:-1] if c <= e["start"] + 1)
    b = min(c for c in edges[1:] if c > a)
    if e["start"] - a > 1 or b - e["end"] > 1 or e["end"] > b + 1:
        # Two or three stray characters are a misread lamp post or window frame.
        return sum(c.isalnum() for c in e["text"]) < 3 and not siblings
    return not siblings and (e["grain"] > 4.5 or b - a < .6 * fps)


def _odd_one(e, real, edges, H):
    """Writing that lasts exactly one shot and matches the colour of no other caption in a video that has a caption style."""
    exact = lambda x: any(abs(x["start"] - a) <= 1 for a in edges[:-1]) and any(abs(x["end"] - b) <= 1 for b in edges[1:])
    shade = lambda x: np.array([int(x["color"][i:i + 2], 16) for i in (1, 3, 5)])
    style = [o for o in real if o is not e and not (exact(o) and sum(o["start"] + 1 < c < o["end"] - 1 for c in edges) == 0)]
    return exact(e) and bool(style) and not _siblings(e, [e, *style], edges, H) and all(np.abs(shade(o) - shade(e)).max() > 60 for o in style)


def _siblings(e, events, edges, H):
    """Captions of the same height on the same line in other shots: a style, not a coincidence."""
    shot = lambda x: sum(c <= x["start"] + 1 for c in edges)
    mid, tall = (lambda x: (x["ink"][1] + x["ink"][3]) / 2), (lambda x: x["ink"][3] - x["ink"][1])
    shade = lambda x: np.array([int(x["color"][i:i + 2], 16) for i in (1, 3, 5)])
    if sum(c.isalnum() for c in e["text"]) < 3 and len(e["text"].split()) < 2 and e["grain"] > 2.5:
        return 0
    return sum(o is not e and shot(o) != shot(e) and np.abs(shade(o) - shade(e)).max() < 40 and abs(mid(o) - mid(e)) < .03 * H and .6 < tall(o) / max(1, tall(e)) < 1.7 for o in events)


def _rejoin(events, info, fps):
    """One caption can be lost for a moment over a busy picture; put its pieces back together."""
    out = []
    for e in sorted(events, key=lambda e: e["start"]):
        for o in out:
            close = all(abs((o["ink"][i] + o["ink"][i + 2]) - (e["ink"][i] + e["ink"][i + 2])) / 2 < 0.04 * info["width"] for i in (0, 1))
            if close and 0 <= e["start"] - o["end"] <= 0.5 * fps and _alike(o["text"], e["text"]) > 0.75:
                keep = o if o["seen"] >= e["seen"] else e
                o.update({**keep, "start": o["start"], "end": e["end"], "seen": o["seen"] + e["seen"]})
                break
        else:
            out.append(dict(e))
    return out


def _mask(crop, others):
    """Pixels of the letters in a crop, their colour, the backdrop's colour and a confidence.

    Letters are thin, spread along the whole line, stand out from what touches them, and
    stay put while the picture behind them moves (`others` = same crop at other times).
    """
    to_lab = lambda c: cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab = to_lab(crop)
    still = np.ones(lab.shape[:2])
    if others:
        still = np.exp(-np.mean([np.linalg.norm(to_lab(o) - lab, axis=2) for o in others], 0) / 15)
    px = lab.reshape(-1, 3)
    cv2.setRNGSeed(1)
    k = min(4, len(px))
    _, lbl, centres = cv2.kmeans(px, k, None, (3, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(lab.shape[:2])
    h = lab.shape[0]
    fat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.3 * h)),) * 2)
    best = None
    for c in range(k):
        m = (lbl == c).astype(np.uint8)
        area = m.mean()
        if area < 0.03 or m.sum() < 12:
            continue
        thin = 1 - cv2.erode(m, fat).sum() / m.sum()
        spread = np.mean([col.any() for col in np.array_split(m, 16, axis=1) if col.size])
        tall = m.any(1).mean()
        halo = (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & (m == 0)
        contrast = np.linalg.norm(lab[halo].mean(0) - centres[c]) if halo.any() else 0
        rim = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()  # letters stop short of the crop's edge
        if contrast < 25:
            continue
        uneven = np.linalg.norm(lab[halo].std(0))  # a plate borders both letters and picture; letters border one thing
        contrast *= np.clip((.65 - area) / .2, 0, 1) / (1 + uneven / 25)
        score = contrast * (1 - rim) ** 3 * thin ** 2 * spread ** 2 * tall * still[m > 0].mean() * min(1, area / 0.1)
        if best is None or score > best[0]:
            count, parts, stats, _ = cv2.connectedComponentsWithStats(m)
            H, W = m.shape
            inside = [i for i in range(1, count) if stats[i, 0] > 0 and stats[i, 1] > 0 and stats[i, 4] > 3
                      and stats[i, 0] + stats[i, 2] < W and stats[i, 1] + stats[i, 3] < H]
            letters = np.isin(parts, inside) & (still > 0.35)
            if letters.sum() < max(12, 0.4 * m.sum()):
                letters = m > 0
            best = (score, letters, centres[c], np.median(lab[halo], 0) if halo.any() else centres[c])
    return best


def _presence(crop, mask, ring, colour):
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    near = np.linalg.norm(lab - colour, axis=2) < 22
    return float(near[mask].mean() - near[ring].mean())


def _time_event(e, marks, frames):
    # Trust the reading seen most often; between ties, the one that kept its spaces.
    said = [r["text"] for r in e["reads"]]
    best = max(e["reads"], key=lambda r: (said.count(r["text"]), len(r["text"]), r["score"]))
    H, W = frames[0].shape[:2]
    x0, y0, x1, y1 = best["box"]
    pad = 0.08 * (y1 - y0)
    x0, y0, x1, y1 = max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(W, int(x1 + pad)), min(H, int(y1 + pad))
    crop = lambda f: frames[f][y0:y1, x0:x1]
    pick = [marks[e["ks"][i]] for i in sorted({int(i) for i in np.linspace(0, len(e["ks"]) - 1, 5)})]
    tries = []
    for f in pick:
        found = _mask(crop(f), [crop(o) for o in pick if o != f])
        if found:
            tries.append((found[0], f, *found[1:]))
    if not tries:
        return None
    _, at, mask, colour, back = max(tries, key=lambda t: t[0])
    core = cv2.erode(mask.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    core = core if core.sum() > 12 else mask
    ring = ~(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if ring.sum() < 12:
        return None
    ref = _presence(crop(at), core, ring, colour)
    here = lambda f: _presence(crop(f), core, ring, colour) > 0.5 * ref
    ks = e["ks"]
    # Follow the letters themselves; the reader may have missed them for a few samples.
    lo, hi = 0, len(frames)
    start, end = marks[ks[0]], marks[ks[-1]] + 1
    while start > lo and here(start - 1):
        start -= 1
    while end < hi and here(end):
        end += 1
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    # A solid plate behind the words: flat backdrop that differs from what is outside it.
    lab = cv2.cvtColor(crop(at).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    m = int(0.9 * (y1 - y0))
    ox0, oy0, ox1, oy1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    outer = cv2.cvtColor(frames[at][oy0:oy1, ox0:ox1].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    rim = np.concatenate([outer[0], outer[-1], outer[:, 0], outer[:, -1]])
    flat = np.median(np.linalg.norm(lab[ring] - back, axis=1)) < 4
    plate = flat and np.linalg.norm(np.median(rim, 0) - back) > 14
    return {"text": best["text"], "start": start, "end": end, "ink": (x0 + cols[0], y0 + rows[0], x0 + cols[-1] + 1, y0 + rows[-1] + 1),
            "color": _hex(colour), "box": _hex(back) if plate else None, "score": best["score"],
            "seen": len(ks), "grain": float(np.median(np.linalg.norm(lab[core] - np.median(lab[core], 0), axis=1))),
            "tilt": float(np.median([r["tilt"] for r in e["reads"]])), "lean": float(np.median([r["lean"] for r in e["reads"]])), "slip": _slip(e["reads"]), "weight": float(mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].mean()), "drift": float(np.ptp([r["box"][1] for r in e["reads"]]) / H)}


def _slip(reads):
    """How far a text slid between its first and last readings, in pixels. Both ends must move: one end alone is something in front of it."""
    same = [r["box"] for r in reads if r["text"] == reads[len(reads) // 2]["text"]]
    if len(same) < 3:
        return 0.0
    d = np.subtract(same[-1], same[0])
    both = lambda p, q: min(abs(p), abs(q)) if p * q > 0 else 0.0
    return float(np.hypot(both(d[0], d[2]), both(d[1], d[3])))


def _hex(lab):
    bgr = cv2.cvtColor(np.float32(lab)[None, None], cv2.COLOR_LAB2BGR)[0, 0]
    b, g, r = (int(round(float(v) * 255)) for v in np.clip(bgr, 0, 1))
    return f"#{r:02x}{g:02x}{b:02x}"


def _group_lines(events, info):
    """Stack lines that share timing and sit together into one text block."""
    W, H = info["width"], info["height"]
    blocks = []
    for e in sorted(events, key=lambda e: (e["start"], e["ink"][1])):
        for b in blocks:
            last = b[-1]
            tall = max(last["ink"][3] - last["ink"][1], e["ink"][3] - e["ink"][1])
            if abs(last["start"] - e["start"]) <= 3 and abs(last["end"] - e["end"]) <= 3 \
                    and 0 <= e["ink"][1] - last["ink"][3] < 1.3 * tall \
                    and min(last["ink"][2], e["ink"][2]) > max(last["ink"][0], e["ink"][0]):
                b.append(e)
                break
        else:
            blocks.append([e])
    out = []
    for i, b in enumerate(blocks, 1):
        x0, y0 = min(e["ink"][0] for e in b), min(e["ink"][1] for e in b)
        x1, y1 = max(e["ink"][2] for e in b), max(e["ink"][3] for e in b)
        font, size = fit_font([(e["text"], e["ink"], e["weight"]) for e in b], H)
        lefts, mids = [e["ink"][0] for e in b], [(e["ink"][0] + e["ink"][2]) / 2 for e in b]
        align = "left" if len(b) > 1 and np.ptp(lefts) < 0.01 * W and np.ptp(mids) > 0.02 * W else "center"
        out.append({"id": f"t{i}", "text": "", "reference_text": "\n".join(e["text"] for e in b),
                    "start_frame": min(e["start"] for e in b), "end_frame": max(e["end"] for e in b),
                    "x": round((x0 + x1) / 2 / W, 4), "y": round((y0 + y1) / 2 / H, 4),
                    "w": round((x1 - x0) / W, 4), "h": round((y1 - y0) / H, 4),
                    "size": round(size, 4), "font": font, "align": align, "color": b[0]["color"], "box": b[0]["box"],
                    "outline": False, "shadow": b[0]["box"] is None, "fade_frames": 0,
                    "confidence": round(min(e["score"] for e in b), 3)})
    return out


def fit_font(lines, H):
    """Closest bundled font by proportions and stroke weight, and its size as a fraction of frame height."""
    best = None
    for name in FONTS:
        f = load_font(name, 200)
        sizes, ratios = [], []
        for text, (x0, y0, x1, y1), weight in lines:
            a, b, c, d = f.getbbox(text)
            if d <= b or c <= a:
                continue
            by_h, by_w = 200 * (y1 - y0) / (d - b), 200 * (x1 - x0) / (c - a)
            sizes.append(by_h)
            ink = np.asarray(f.getmask(text, "L"), np.float32).mean() / 255
            ratios.append(abs(np.log(by_h / by_w)) + .7 * abs(np.log(max(weight, .02) / ink)))
        if sizes and (best is None or np.mean(ratios) < best[0]):
            best = (np.mean(ratios), name, float(np.median(sizes)) / H)
    return (best[1], best[2]) if best else ("bold", 0.04)


# ---------- drawing ----------

@functools.lru_cache(maxsize=256)
def load_font(name, size):
    path = ROOT / "assets" / "fonts" / FONTS[name] if name in FONTS else name
    return ImageFont.truetype(str(path), size)


def undrawable(t):
    """Characters the chosen font lacks (emoji, some scripts); they would come out as boxes."""
    font = load_font(t.get("font", "bold"), 40)
    blank = bytes(font.getmask("\uffff"))
    return sorted({c for c in t["text"] if not c.isspace() and c not in "\u200c\u200d\ufe0f" and bytes(font.getmask(c)) == blank})


def wrap(text, font, limit):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and font.getlength(trial) > limit:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def line_count(t, W, H):
    """How many lines a text block takes at its size."""
    return len(wrap(t["text"], load_font(t.get("font", "bold"), max(8, round(t["size"] * H))), .9 * W))


def keep_lines(t, before, W, H):
    """After a text grew: the largest size, up to the one asked for, that does not break it into more lines."""
    size, lines = t["size"], line_count({**t, "size": before}, W, H)
    longest = lambda k: max(load_font(t.get("font", "bold"), max(8, round(k * H))).getlength(w) for w in t["text"].split() or [""])
    while size > before and (line_count({**t, "size": size}, W, H) > lines or longest(size) > .9 * W):
        size = max(before, size - .0005)
    return round(size, 4)


def draw(t, W, H):
    """Render one text block: (premultiplied BGR float, alpha, x, y) ready to composite."""
    size = max(8, round(t["size"] * H))
    limit = 0.9 * W
    font = load_font(t.get("font", "bold"), size)
    lines = wrap(t["text"], font, limit)
    longest = max(font.getlength(l) for l in lines)
    if longest > limit:  # one very long word
        size = max(8, int(size * limit / longest))
        font = load_font(t.get("font", "bold"), size)
        lines = wrap(t["text"], font, limit)
    boxes = [font.getbbox(l) for l in lines]
    asc, desc = font.getmetrics()
    pitch = round((asc + desc) * (0.98 if t.get("font") == "condensed" else 0.86))
    top, bottom = boxes[0][1], (len(lines) - 1) * pitch + boxes[-1][3]
    ink_w, ink_h = max(b[2] - b[0] for b in boxes), bottom - top
    pad_x, pad_y = (round(0.42 * size), round(0.28 * size)) if t.get("box") else (0, 0)
    stroke = max(1, round(size * 0.07)) if t.get("outline") else 0
    margin = max(pad_x, pad_y) + stroke + round(size * 0.25) + 2
    im = Image.new("RGBA", (int(ink_w + 2 * margin), int(ink_h + 2 * margin)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if t.get("box"):
        d.rounded_rectangle((margin - pad_x, margin - pad_y, margin + ink_w + pad_x, margin + ink_h + pad_y),
                            radius=round(0.22 * size), fill=t["box"])

    def letters(draw_on, fill, dx=0, dy=0, **kw):
        for i, (line, b) in enumerate(zip(lines, boxes)):
            x = margin - b[0] + (0 if t.get("align") == "left" else (ink_w - (b[2] - b[0])) / 2)
            draw_on.text((x + dx, margin - top + i * pitch + dy), line, font=font, fill=fill, **kw)
    if t.get("shadow") and not t.get("box"):
        soft = Image.new("L", im.size, 0)
        letters(ImageDraw.Draw(soft), 150, 0, size * 0.03)
        soft = cv2.GaussianBlur(np.asarray(soft), (0, 0), max(1.0, size * 0.07))
        shade = Image.new("RGBA", im.size, (0, 0, 0, 0))
        shade.putalpha(Image.fromarray(soft))
        im = Image.alpha_composite(im, shade)
        d = ImageDraw.Draw(im)
    dark = _luma(t["color"]) < 110
    letters(d, t["color"], **({"stroke_width": stroke, "stroke_fill": "white" if dark else "black"} if stroke else {}))
    a = np.asarray(im).astype(np.float32) / 255
    alpha = a[..., 3:]
    x = round(t["x"] * W - im.width / 2)
    y = round(t["y"] * H - im.height / 2)
    # Keep the ink inside the picture whatever the plan asks for.
    edge = round(0.02 * W)
    x = min(max(x, edge - margin + pad_x), W - edge - im.width + margin - pad_x)
    y = min(max(y, edge - margin + pad_y), H - edge - im.height + margin - pad_y)
    return a[..., 2::-1] * alpha * 255, alpha, x, y


def _luma(colour):
    from PIL import ImageColor
    r, g, b = ImageColor.getrgb(colour)[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def composite(frame, art, opacity=1.0):
    rgb, alpha, x, y = art
    H, W = frame.shape[:2]
    h, w = alpha.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sy, sx = slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (region * (1 - alpha[sy, sx] * opacity) + rgb[sy, sx] * opacity + 0.5).astype(np.uint8)
