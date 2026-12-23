"""Find the effects in a reference: object flashes, strobes, silhouettes, letter flashes, grids, colour switches, light leaks.

Everything is measured from the pixels. Frames are 0-based; `end_frame` is the first frame without the effect.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import vision

OBJECTS = ["building", "tree", "window", "tower", "lamp post", "bridge", "net or fence", "car", "boat", "rock", "mountain", "sign", "door", "chair",
           "table", "plant", "food", "cup", "computer", "ball", "umbrella", "person", "animal", "wall", "sky", "water", "road"]


# ---------- solid fills ----------

def flat_light(f):
    """Where a frame is one flat, light, neutral colour: (interior, everything of that kind)."""
    low, high = f.min(2), f.max(2)
    base = (low >= 160) & (high.astype(np.int16) - low <= 22)
    g = f[..., 1]
    rough = cv2.dilate(g, np.ones((3, 3), np.uint8)) - cv2.erode(g, np.ones((3, 3), np.uint8))
    return base & (rough <= 9), base


def _jump(a, b):
    return cv2.absdiff(a, b).max(2)


class Lit:
    """flat_light of every frame, worked out once and kept packed."""

    def __init__(self, frames):
        self.frames, self.kept = frames, {}

    def __call__(self, t):
        if t not in self.kept:
            m = flat_light(self.frames[t])[0]
            self.kept[t] = np.packbits(m), m.shape
        bits, shape = self.kept[t]
        return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape) > 0


def _switches(frames, lit, t, back, least):
    """Flat regions present in frame t that were something else in frame `back`."""
    now = frames[t]
    inside, changed = lit(t), _jump(now, frames[back]) > 24
    new = inside & changed
    if new.sum() < least:
        return []
    H, W = new.shape
    joined = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = []
    for i in np.flatnonzero(stats[:, 4] >= least):
        if i == 0:
            continue
        x, y, w, h = stats[i, :4]
        part = slice(max(0, y - 9), min(H, y + h + 9)), slice(max(0, x - 9), min(W, x + w + 9))
        blob, crop = lbl[part] == i, now[part]
        core = blob & new[part]
        if core.sum() < least:
            continue
        colour = np.median(crop[core], 0)
        same = np.abs(crop.astype(np.int16) - colour).max(2) <= 7
        if same[core].mean() < .85:
            continue
        # Backdrop uncovered by something moving off it has the colour of what is around it.
        shape = blob.astype(np.uint8)
        ring = (cv2.dilate(shape, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(shape, np.ones((7, 7), np.uint8)) == 0)
        if ring.any() and (np.abs(crop[ring].astype(np.int16) - colour).max(1) <= 4).mean() > .6:
            continue
        # A real fill arrives whole. The leading edge of a passing white van does not.
        near = inside[part] & same
        pieces = cv2.connectedComponents(near.astype(np.uint8))[1]
        touching = np.isin(pieces, np.unique(pieces[core])) & near
        if changed[part][touching].mean() < .7:
            continue
        # One step outward picks up the soft edge the encoder leaves.
        full, keep = np.zeros((H, W), bool), np.zeros((H, W), bool)
        full[part] = (cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & changed[part]
        keep[part] = core
        out.append({"mask": full, "core": np.nonzero(keep), "colour": colour, "spread": float(crop[core].astype(np.float32).std(0).max())})
    return out


def _still_filled(f, fill):
    return (np.abs(f[fill["core"]].astype(np.int16) - fill["colour"]).max(1) <= 12).mean() > .7


def find_fills(frames, edges, fps, title=None):
    """Every short solid fill: {start, end, mask, colour, before} where `before` is a frame showing the real object."""
    h, w = frames[0].shape[:2]
    least, longest, lit = max(12, .00004 * w * h), int(round(fps * 1.0)), Lit(frames)

    def one_shot(a, b):
        found = []
        for t in range(a + 1, b):
            for s in _switches(frames, lit, t, t - 1, least):
                e = t + 1
                while e < b and e - t <= longest and _still_filled(frames[e], s):
                    e += 1
                if e - t > longest:
                    continue
                if e < b:  # the object must come back
                    swing = _jump(frames[t], frames[t - 1])[s["core"]].mean()
                    if _jump(frames[e], frames[t - 1])[s["core"]].mean() > .6 * swing:
                        continue
                found.append({**s, "start": t, "end": e, "before": t - 1})
        # Fills already there on a shot's first frame are found by looking back from the frame where they leave.
        for t in range(a + 1, min(b, a + longest + 1)):
            for s in _switches(frames, lit, t - 1, t, least):
                if all(_still_filled(frames[k], s) for k in range(a, t - 1)) and not any(f["end"] == t and (f["mask"] & s["mask"]).any() for f in found):
                    found.append({**s, "start": a, "end": t, "before": t})
        return found
    with ThreadPoolExecutor(4) as pool:
        found = [f for part in pool.map(one_shot, edges, edges[1:]) for f in part]
    found, house = _house_colour(found, w * h)
    if title:
        found += [f for f in _coloured_letters(frames, title, longest) if not any(o["start"] < f["end"] and o["end"] > f["start"] and (o["mask"] & f["mask"]).any() for o in found)]
    if house is not None:
        with ThreadPoolExecutor(4) as pool:
            extra = [f for part in pool.map(lambda a, b: _by_colour(frames, a, b, house, longest), edges, edges[1:]) for f in part]
        for f in extra:
            twin = next((o for o in found if abs(o["start"] - f["start"]) <= 1 and abs(o["end"] - f["end"]) <= 1 and (o["mask"] & f["mask"]).any()), None)
            if twin:
                twin["mask"] |= f["mask"]
            elif not any(o["start"] < f["end"] and o["end"] > f["start"] and (o["mask"] & f["mask"]).any() for o in found):
                found.append(f)
    found = _changes(found)
    # A speck on its own is a glint; a speck in a row of flashes is a flash.
    big = [f for f in found if f["mask"].sum() > .0006 * w * h]
    keep, more = list(big), True
    while more:
        more = [f for f in found if not any(f is k for k in keep) and any(-1 <= max(f["start"], k["start"]) - min(f["end"], k["end"]) <= 3 for k in keep)]
        keep += more
    return keep


def _coloured_letters(frames, title, longest):
    """Letters of the title that light up in a colour other than the usual near-white: title-coloured, then flat in another colour, then back."""
    from PIL import ImageColor
    h, w = frames[0].shape[:2]
    own = np.array(ImageColor.getrgb(title["color"])[::-1], np.int16)
    x0, x1 = (max(0, min(w, round((title["x"] + k * (title["w"] / 2 + .02)) * w))) for k in (-1, 1))
    y0, y1 = (max(0, min(h, round((title["y"] + k * (title["h"] / 2 + .02)) * h))) for k in (-1, 1))
    crop = lambda t: frames[t][y0:y1, x0:x1]
    titled = lambda f: np.abs(f.astype(np.int16) - own).max(2) < 40
    out = []
    for t in range(title["start_frame"] + 1, title["end_frame"]):
        now, was = crop(t), crop(t - 1)
        fresh = titled(was) & (_jump(now, was) > 60)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(fresh.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, 3] < .5 * title["h"] * h:
                continue
            core = cv2.erode((lbl == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if core.sum() < 12:
                continue
            shape = (lbl == i).astype(np.uint8)
            ring = (cv2.dilate(shape, np.ones((11, 11), np.uint8)) > 0) & (cv2.dilate(shape, np.ones((5, 5), np.uint8)) == 0)
            # Someone walking across the word changes what is around the letter too, and covers it a strip at a time.
            if (_jump(now, was)[ring] > 40).mean() > .15 or titled(now)[ring].mean() > .25:
                continue
            colour = np.median(now[core], 0)
            still = lambda k: (np.abs(crop(k)[core].astype(np.int16) - colour).max(1) <= 16).mean() > .8
            e = t
            while e < title["end_frame"] and e - t <= longest and still(e):
                e += 1
            if e == t or e - t > longest or e >= title["end_frame"] or titled(crop(e))[core].mean() < .7:
                continue
            mask, where = np.zeros((h, w), bool), np.nonzero(core)
            mask[y0:y1, x0:x1] = lbl == i
            out.append({"mask": mask, "core": (where[0] + y0, where[1] + x0), "colour": colour, "spread": 0.0, "start": t, "end": e, "before": t - 1})
    alike = lambda f: sum(np.abs(f["colour"] - o["colour"]).max() <= 16 for o in out)
    return [f for f in out if alike(f) > 1]


def _by_colour(frames, a, b, house, longest):
    """Fills that only show once the colour is known: specks too small to look flat, and fills over a sky nearly as light."""
    near = {}

    def close(t):
        if t not in near:
            near[t] = np.abs(frames[t].astype(np.int16) - house).max(2)
            near.pop(t - longest - 3, None)
        return near[t]
    out = []
    for t in range(a, b):
        now, other = close(t), t - 1
        if t == a:
            continue
        jump = _jump(frames[t], frames[other])
        fresh = (now <= 7) & (close(other) > 7) & (jump > 9)
        if fresh.sum() < 12:
            continue
        joined = cv2.morphologyEx(fresh.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for i in range(1, n):
            blob = lbl == i
            core = blob & fresh
            size = core.sum()
            large = size > .004 * now.size
            if size < 12 or size < .5 * stats[i, 4] or jump[core].mean() < (14 if large else 45) or now[core].mean() > (2.5 if large else 6):
                continue
            still = lambda k: (np.abs(frames[k][core].astype(np.int16) - house).max(1) <= 12).mean() > .7
            e = t + 1
            while e < b and e - t <= longest and still(e):
                e += 1
            if e - t > longest:
                continue
            if e < b and _jump(frames[e], frames[other])[core].mean() > .6 * jump[core].mean():
                continue
            out.append({"mask": blob & (jump > 6), "core": np.nonzero(core), "colour": np.median(frames[t][core], 0), "spread": 0.0, "start": t, "end": e, "before": other})
    return out


def _house_colour(found, pixels):
    """Editors flash one colour throughout. Fills of any other shade are glints and passing highlights."""
    sure = [f for f in found if len(f["core"][0]) > .002 * pixels and f["spread"] < 3.6]
    if not sure:
        return [], None
    score = lambda c: sum(len(f["core"][0]) ** .5 for f in sure if np.abs(f["colour"] - c).max() <= 10)
    house = max((f["colour"] for f in sure), key=score)
    # A tiny fill is paled by its surroundings, so the smaller it is the more its shade may differ.
    return [f for f in found if np.abs(f["colour"] - house).max() <= (8 if len(f["core"][0]) > .001 * pixels else 13)], house


def _changes(found):
    """Join pieces of one tiny drifting flash, and start a new flash when a filled shape grows into another."""
    found = sorted(found, key=lambda f: (f["start"], f["end"]))
    out = []
    reach = np.ones((7, 7), np.uint8)
    for f in found:
        for o in out:
            touches = (cv2.dilate(o["mask"].astype(np.uint8), reach) > 0) & f["mask"]
            if not touches.any():
                continue
            alike = .4 < f["mask"].sum() / o["mask"].sum() < 2.5
            if o["start"] < f["start"] == o["end"] and alike and touches.sum() > .4 * min(f["mask"].sum(), o["mask"].sum()):
                o["end"] = f["end"]
                f = None
                break
            if o["start"] < f["start"] < o["end"] and o["end"] - f["end"] in (-1, 0, 1):
                f["mask"], o["end"] = f["mask"] | o["mask"], f["start"]
        if f:
            out.append(f)
    return out


def merge_parts(fills):
    """Fills that come and go together are one flash with several parts."""
    groups = {}
    for f in fills:
        groups.setdefault((f["start"], f["end"]), []).append(f)
    return [{"start": k[0], "end": k[1], "before": v[0]["before"], "colour": np.median([f["colour"] for f in v], 0),
             "masks": [f["mask"] for f in v], "mask": np.any([f["mask"] for f in v], 0)} for k, v in sorted(groups.items())]


def deliberate(groups, edges, frames):
    """Keep flashes somebody made; drop lights that flicker by themselves.

    An editor's flashes come one after another. Screens, headlights and glitter come and go on top of each other, and they are
    pure clipped white, a level no shaded part of a picture reaches by chance.
    """
    out = []
    for a, b in zip(edges, edges[1:]):
        mine = [g for g in groups if a <= g["start"] < b]
        crossing = [g for g in mine if any(o is not g and min(g["end"], o["end"]) > max(g["start"], o["start"]) for o in mine)]
        if len(crossing) > max(1, .3 * len(mine)):
            continue
        out += [g for g in mine if not (g["colour"].min() > 246 and g["mask"].mean() < .004)]
    return out


def not_a_cut(frames, c):
    """True when frame c differs from the one before only because something was filled or emptied."""
    a, b = frames[c - 1], frames[c]
    white = flat_light(a)[1] ^ flat_light(b)[1]
    if white.mean() < .004:
        return False
    rest = ~(cv2.dilate(white.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    moved = (_jump(a, b)[rest] > 25).mean() if rest.mean() > .1 else 1.0
    if moved < .12 or c < 2:
        return bool(moved < .12)
    # With a moving camera everything shifts a little on every frame; a cut shifts far more than the frame before it did.
    return bool(moved < .6 and moved < 1.5 * (_jump(frames[c - 2], a)[rest] > 25).mean())


def _hex(bgr):
    b, g, r = (int(round(float(v))) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _box(mask):
    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return [round(float(v), 4) for v in ((xs[0] + xs[-1] + 1) / 2 / w, (ys[0] + ys[-1] + 1) / 2 / h, (xs[-1] + 1 - xs[0]) / w, (ys[-1] + 1 - ys[0]) / h)]


def overlap(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def what_is(frame, mask):
    """Name the object under a mask from the picture without the fill."""
    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    m = int(.35 * max(ys[-1] - ys[0], xs[-1] - xs[0])) + 12
    crop = frame[max(0, ys[0] - m):ys[-1] + m, max(0, xs[0] - m):xs[-1] + m].copy()
    keep = mask[max(0, ys[0] - m):ys[-1] + m, max(0, xs[0] - m):xs[-1] + m]
    crop[~keep] = (crop[~keep] * .35 + 90).astype(np.uint8)
    return vision.name(vision.describe([crop]), OBJECTS)[0]


# ---------- grids ----------

def find_grids(frames, edges, fps):
    """Tiles that light up one by one on a black canvas."""
    n, best = len(frames), []
    small = np.stack([cv2.resize(frames[i], (120, 120), interpolation=cv2.INTER_AREA).max(2) for i in range(n)])
    for rows, cols in ((3, 3), (2, 2), (4, 4), (2, 3), (3, 2)):
        ch, cw = 120 // rows, 120 // cols
        cells = small[:, :ch * rows, :cw * cols].reshape(n, rows, ch, cols, cw)[:, :, 2:-2, :, 2:-2]
        dark = np.percentile(cells, 97, axis=(2, 4)).reshape(n, -1) < 14
        k = 0
        while k < n:
            lit = (~dark[k]).sum()
            if not 0 < lit <= max(1, rows * cols // 3):
                k += 1
                continue
            e = k
            while e + 1 < n and not (dark[e + 1] & ~dark[e]).any() and dark[e + 1].any():
                e += 1
            # The full grid stays a moment after its last tile, until the next cut.
            stop = min([x for x in edges if x > e + 1] or [n]) if (~dark[e]).sum() >= rows * cols - 1 else e + 1
            on = {int(c): int(k + np.argmax(~dark[k:e + 1, c])) for c in range(rows * cols) if (~dark[k:e + 1, c]).any()}
            if e + 1 < n and stop > e + 1:
                on.update({c: e + 1 for c in range(rows * cols) if c not in on})
            if len(on) >= max(3, .6 * rows * cols) and len(set(on.values())) >= 3 and e - k > .3 * fps:
                best.append({"type": "grid", "start_frame": int(k), "end_frame": int(stop), "rows": rows, "cols": cols,
                             "tiles": [{"row": c // cols, "col": c % cols, "start_frame": t} for c, t in sorted(on.items(), key=lambda x: (x[1], x[0]))]})
            k = e + 1
    best.sort(key=lambda g: (-len({t["start_frame"] for t in g["tiles"]}), len(g["tiles"])))
    out = []
    for g in best:
        if all(g["end_frame"] <= o["start_frame"] or g["start_frame"] >= o["end_frame"] for o in out):
            out.append(g)
    return out


# ---------- colour switches ----------

def find_grey(thumbs, fps):
    """Stretches without any colour, each at least a third of a second, next to a stretch with colour."""
    px = thumbs.reshape(len(thumbs), -1, 3)
    colour = np.percentile(px.max(2) - px.min(2), 90, axis=1)
    grey, out, k, n = colour < 9, [], 0, len(thumbs)
    while k < n:
        if not grey[k]:
            k += 1
            continue
        e = k
        while e < n and grey[e]:
            e += 1
        lit = px[k:e].mean() > 6  # black frames have no colour either
        if e - k >= fps / 3 and lit and ((e < n and np.median(colour[e:e + 6]) > 18) or (k > 0 and np.median(colour[max(0, k - 6):k]) > 18)):
            out.append({"type": "bw_to_colour", "start_frame": k, "end_frame": e})
        k = e
    return out


# ---------- light leaks ----------

def find_leaks(thumbs, edges, fps):
    """A soft, warm glow that swells from one side and fades again, laid over an otherwise steady shot or a cut."""
    out = []
    n, h, w = thumbs.shape[:3]
    for a, b in zip(edges, edges[1:]):
        if b - a < max(8, fps * .3):
            continue
        T = thumbs[a:b]
        base = np.percentile(T, 20, axis=0)
        extra = np.clip(T - base, 0, None)
        warm = np.clip(extra[..., 2] - .5 * extra[..., 0], 0, None) * (extra[..., 2] >= extra[..., 1] * .95)
        soft = np.stack([cv2.GaussianBlur(x, (0, 0), 3) for x in warm])
        level = (soft > 22).mean((1, 2))
        # A leak lies over a cut or fades within its shot. A glow that is cut off belongs to the scene.
        across = lambda t: 0 < t < n and all(np.clip(thumbs[u][..., 2] - thumbs[u][..., 0], 0, None).mean() > 45 for u in (t - 1, t))
        k = 0
        while k < len(level):
            if level[k] < .1:
                k += 1
                continue
            e = k
            while e < len(level) and level[e] >= .1:
                e += 1
            m = k + int(np.argmax(level[k:e]))
            glow, d = soft[m], e - k
            # Soft all over, brightest at the rim of the frame, no hard edges, and brief.
            rough = np.abs(np.diff(warm[m], axis=1)).mean() / max(warm[m].mean(), 1)
            rim = np.r_[glow[:, :3].ravel(), glow[:, -3:].ravel(), glow[:3].ravel(), glow[-3:].ravel()].max()
            whole = (k > 0 or across(a)) and (e < len(level) or across(b))
            fine = lambda x: x - cv2.GaussianBlur(x, (0, 0), 2)
            under = np.corrcoef(fine(T[m].mean(2)).ravel(), fine(base.mean(2)).ravel())[0, 1]  # the scene still shows through
            if whole and under > .4 and 4 <= d <= 1.6 * fps and level[m] > .18 and rough < .12 and rim > .8 * glow.max():
                x = float((glow.sum(0) * (np.arange(w) + .5)).sum() / glow.sum() / w)
                y = float((glow.sum(1) * (np.arange(h) + .5)).sum() / glow.sum() / h)
                peak = extra[m][glow > .8 * glow.max()].mean(0)
                out.append({"type": "light_leak", "start_frame": int(a + k), "end_frame": int(a + e), "peak_frame": int(a + m), "x": round(x, 3), "y": round(y, 3),
                            "color": _hex(np.clip(peak / max(peak.max(), 1) * 255, 0, 255)), "strength": round(float(min(1, glow.max() / 255)), 3)})
            k = e
    return out


# ---------- everything together ----------

def find_effects(frames, thumbs, edges, fps, title=None, masks_dir=None, captions=()):
    """The effect timeline of a video. `title` is the settled title block, if there is one."""
    n, out = len(frames), []
    grids = find_grids(frames, edges, fps)
    in_grid = lambda t: any(g["start_frame"] <= t < g["end_frame"] for g in grids)
    kinds = {}
    for g in deliberate(merge_parts([f for f in find_fills(frames, edges, fps, title) if not in_grid(f["start"])]), edges, frames):
        s, e = g["start"], g["end"]
        shot = next(i for i, x in enumerate(edges[1:]) if s < x)
        x, y, w, h = _box(g["mask"])
        item = {"start_frame": int(s), "end_frame": int(e), "shot": shot + 1, "color": _hex(g["colour"]), "x": x, "y": y, "w": w, "h": h,
                "area": round(float(g["mask"].mean()), 5)}
        was = frames[g["before"]]
        if any(c["start_frame"] < e and c["end_frame"] > s and abs(c["x"] - x) < c["w"] / 2 + .02 and abs(c["y"] - y) < c["h"] / 2 + .02 for c in captions):
            continue  # white captions are flat and white too
        if title and title["start_frame"] <= s < title["end_frame"] and _on_title(g["mask"], was, title):
            item.update(type="letter_flash", letter=None)
        elif e == edges[shot + 1] < n and e - s >= 2 and len(g["masks"]) <= 3 and (fit := _next_subject(frames[e], g["mask"])) > .5:
            item.update(type="silhouette", subject="person", match=round(fit, 3))
        else:
            again = next((k for k in reversed(out) if k["type"] == "object_flash" and k["shot"] == shot + 1 and overlap(kinds[id(k)], g["mask"]) > .6), None)
            kind = (again["object"], again["object_confidence"]) if again else what_is(was, g["mask"])
            item.update(type="object_flash", object=kind[0], object_confidence=round(kind[1], 2), pieces=len(g["masks"]), repeats=again["id"] if again else None)
        item["id"] = f"e{len(out) + 1}"
        kinds[id(item)] = g["mask"]
        if masks_dir is not None:
            name = f"{item['id']}.png"
            cv2.imwrite(str(masks_dir / name), g["mask"].astype(np.uint8) * 255)
            item["mask"] = f"masks/{name}"
        out.append(item)
    letters = [e for e in out if e["type"] == "letter_flash"]
    for i, e in enumerate(letters, 1):
        e["letter"] = i
    rest = grids + find_grey(thumbs, fps) + find_leaks(thumbs, edges, fps)
    for i, e in enumerate(rest, len(out) + 1):
        e["id"] = f"e{i}"
        e.setdefault("shot", next(k for k, x in enumerate(edges[1:], 1) if e["start_frame"] < x))
    return sorted(out + rest, key=lambda e: (e["start_frame"], e["end_frame"]))


def _on_title(mask, was, title):
    h, w = mask.shape
    x0, x1 = (title["x"] - title["w"] / 2 - .02) * w, (title["x"] + title["w"] / 2 + .02) * w
    y0, y1 = (title["y"] - title["h"] / 2 - .02) * h, (title["y"] + title["h"] / 2 + .02) * h
    ys, xs = np.nonzero(mask)
    if ((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)).mean() < .9:
        return False
    from PIL import ImageColor
    want = np.array(ImageColor.getrgb(title["color"])[::-1], np.float32)
    return bool((np.abs(was[mask].astype(np.float32) - want).max(1) < 60).mean() > .5)


def _next_subject(frame, mask):
    """How well a fill matches the outline of someone in the next shot, in the same place."""
    who = vision.people(frame, .3)
    fits = [overlap(p["mask"] > .5, mask) for p in who]
    if len(who) > 1:
        fits.append(overlap(np.any([p["mask"] > .5 for p in who], 0), mask))
    return max(fits, default=0.0)


def runs(effects, kind, gap=3):
    """Flashes that follow each other closely, as (start, end, count)."""
    out = []
    for e in effects:
        if e["type"] != kind:
            continue
        if out and e["shot"] == out[-1][3] and e["start_frame"] - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e["end_frame"]), out[-1][2] + 1, e["shot"])
        else:
            out.append((e["start_frame"], e["end_frame"], 1, e["shot"]))
    return [r[:3] for r in out]
