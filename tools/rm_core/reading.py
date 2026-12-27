"""Turns a reference reel into a draft recipe, by measuring it (layout.py) and writing down what was found as layers.

The draft is a starting point. rebuild.py says how much of the reference it explains, and Claude corrects the rest by eye.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import cli, layout, media, scene

LONG = 480  # long side of the picture most measurements are made on
INK = np.float32([.114, .587, .299])


class Reel:
    """The reference, read at whatever size and part is asked for."""

    def __init__(self, path):
        self.info = media.probe(path)
        self.fps = float(media.Fraction(self.info["fps"]))
        self.w, self.h = self.info["width"], self.info["height"]
        self.n = None

    def part(self, box=(0, 0, 1, 1), start=0, end=None, long=LONG):
        """Frames start..end of a part of the picture (given in shares), as one block of pixels."""
        x, y, w, h = box
        k = min(1.0, long / max(w * self.w, h * self.h))
        size = media.even(w * self.w * k), media.even(h * self.h * k)
        out = []
        for f in media.read_frames(self.info, *size, self.info["fps"], start=max(0, start - .25) / self.fps, count=None if end is None else end - start, crop=None if tuple(box) == (0, 0, 1, 1) else box):
            out.append(f)
        if tuple(box) == (0, 0, 1, 1) and start == 0 and end is None:
            self.n = len(out)
        return np.stack(out)


def tiny(f, long=48):
    k = long / max(f.shape[:2])
    return cv2.resize(f, (max(4, round(f.shape[1] * k)), max(4, round(f.shape[0] * k))), interpolation=cv2.INTER_AREA).astype(np.float32)


def recolour(a, b):
    """The colour change that turns picture a into b: (12 numbers in red-green-blue order, how much of b it explains, how strong it is)."""
    A, B = tiny(a)[..., ::-1].reshape(-1, 3) / 255, tiny(b)[..., ::-1].reshape(-1, 3) / 255
    ok = ((B > .02) & (B < .98)).all(1)
    if ok.sum() < 60:
        ok = np.ones(len(A), bool)
    X = np.c_[A, np.ones(len(A))]
    ridge = 1e-2 * len(A) / 100 * np.diag([1, 1, 1, .01])
    base = np.eye(4)[:, :3]
    m = np.linalg.solve(X[ok].T @ X[ok] + ridge, X[ok].T @ B[ok] + ridge @ base)
    left = np.clip(X @ m, 0, 1) - B
    spread = ((B - B.mean(0)) ** 2).sum()
    fits = 1 - (left ** 2).sum() / max(spread, 1e-6)
    return [round(float(v), 4) for v in m.T.ravel()], float(fits), float(np.abs(np.clip(X @ m, 0, 1) - A).mean())


def like(a, b):
    """1 for the same picture, whatever its brightness; near 0 for unrelated ones."""
    x, y = tiny(a).reshape(-1, 3), tiny(b).reshape(-1, 3)
    x, y = x - x.mean(0), y - y.mean(0)
    return float((x * y).sum() / max(np.sqrt((x ** 2).sum() * (y ** 2).sum()), 1e-6))


def plain(f):
    """The one colour a picture consists of, or None."""
    t = tiny(f)
    c = np.median(t.reshape(-1, 3), 0)
    return c if np.percentile(np.abs(t - c).max(2), 92) < 14 else None


def hexed(c):
    return "#%02x%02x%02x" % tuple(int(round(min(max(v, 0), 255))) for v in (c[2], c[1], c[0]))


# ---------- pictures that belong together ----------

class Shot:
    """One picture in one window for a while, with the moments its colours are changed or something else is put in front of it."""

    def __init__(self, piece, box, spots):
        self.cells, self.box, self.spots = dict(piece.cells), box, spots
        self.start, self.end, self.steady = piece.start, piece.end, piece.steady
        self.treated, self.inserts = [], []

    def view(self, V, t, margin=2):
        x0, y0, x1, y1 = self.box
        return V[t, y0 + margin:y1 - margin, x0 + margin:x1 - margin]


def string_together(V, shots, fps, apart=()):
    """Join runs that are one picture under different colours (flashes, negatives, black and white), and find brief inserts."""
    lanes = {}
    for s in shots:
        lanes.setdefault((s.box, s.steady and len(s.cells)), []).append(s)
    out, brief = [], max(2, round(.17 * fps))
    for key, lane in lanes.items():
        lane.sort(key=lambda s: s.start)
        if not key[1]:
            out += lane
            continue
        done = []
        i = 0
        while i < len(lane):
            s = lane[i]
            while i + 1 < len(lane) and lane[i + 1].start == s.end and s.end not in apart:
                q = lane[i + 1]
                mine = s.view(V, s.end - 1)
                m, fits, strong = recolour(mine, s.view(V, q.start))
                # Colour alone can fit two different plain pictures, so the shapes have to agree as well.
                same = fits > .8 and like(mine, s.view(V, q.start)) ** 2 > .3
                if same:
                    if strong > .035:
                        s.treated.append((q.start, q.end, None))
                    s.end = q.end
                    i += 1
                    continue
                after = lane[i + 2] if i + 2 < len(lane) and lane[i + 2].start == q.end else None
                if after is not None and q.end - q.start <= brief + 2 and like(mine, s.view(V, after.start)) > .9 and recolour(mine, s.view(V, after.start))[2] < .05:
                    s.inserts.append(q)
                    s.end = after.end
                    i += 2
                    continue
                break
            done.append(s)
            i += 1
        # A run of one flat colour just before a picture is that picture flashing on.
        k = 0
        while k < len(done):
            s = done[k]
            c = plain(s.view(V, s.start)) if s.end - s.start <= brief else None
            if c is not None and k + 1 < len(done) and done[k + 1].start == s.end:
                n = done[k + 1]
                n.treated.append((s.start, s.end, c))
                n.start = s.start
                done.pop(k)
                continue
            k += 1
        # A frame or two that are both neighbours at once, one laid over the other, are the change between them and not a picture of their own.
        k = 1
        while k < len(done) - 1:
            p, s, q = done[k - 1:k + 2]
            if s.end - s.start <= 2 and p.end == s.start and q.start == s.end and not s.treated:
                share, left = both(p.view(V, p.end - 1), q.view(V, q.start), s.view(V, s.start))
                if left < .35:
                    if share < .5:
                        p.end = s.end
                    else:
                        q.start = s.start
                    done.pop(k)
                    continue
            k += 1
        out += done
    for s in out:
        s.treated = settle(V, s) if s.treated else []
    return sorted(out, key=lambda s: (s.start, s.box))


def both(a, b, f):
    """How well a frame is a mixture of two others: (share of the second, what is left unexplained compared with its own contrast)."""
    A, B, F = (tiny(x, 32).reshape(-1, 3).astype(np.float32) for x in (a, b, f))
    if B.shape != A.shape or F.shape != A.shape:
        return 0, 9.0
    X = np.stack([A.mean(1), B.mean(1), np.ones(len(A))], 1)
    y = F.mean(1)
    k, *_ = np.linalg.lstsq(X, y, rcond=None)
    rest = y - X @ k
    if y.std() < 6 or k[0] < -.1 or k[1] < -.1:
        return 0, 9.0
    return float(np.clip(k[1], 0, None) / max(np.clip(k[:2], 0, None).sum(), 1e-6)), float(rest.std() / y.std())


def flashes_over(V, shots, known=(), most=4):
    """Cuts softened by a frame or a few in which both pictures show at once, often brightened: [(last clean frame, first clean frame, shares of the second, gain, lift)].

    Moves the cut to the middle of the change, as `soften` expects. Cuts inside a `known` slow change are already explained and stay as they are.
    """
    def fit(columns, y):
        X = np.stack([*columns, np.ones(len(y))], 1)
        k, *_ = np.linalg.lstsq(X, y, rcond=None)
        return k, float((y - X @ k).std() / max(y.std(), 1e-6))
    out = []
    lanes = {}
    for s in shots:
        if s.steady:
            lanes.setdefault((s.box, len(s.cells)), []).append(s)
    for lane in lanes.values():
        lane.sort(key=lambda s: s.start)
        for p, q in zip(lane, lane[1:]):
            t = p.end
            if q.start != t or min(p.end - p.start, q.end - q.start) < 3 or any(a <= t <= b for a, b, *_ in known):
                continue
            first, last = max(p.start + 1, t - most), min(q.end - 1, t + most)
            look = lambda i: tiny(p.view(V, i), 32).astype(np.float32).mean(2).ravel()
            grey = {i: look(i) for i in range(first - 1, last + 1)}
            mixed = {}
            for i in range(first, last):
                # Each frame against the nearest frames that could be clean, on either side.
                best = None
                for a in range(max(first - 1, i - most), min(i, t + 2)):
                    for b in range(max(i + 1, t - 1), min(last, i + most) + 1):
                        P, Q, y = grey[a], grey[b], grey[i]
                        if min(P.std(), Q.std(), y.std()) < 6 or np.corrcoef(P, Q)[0, 1] > .6:
                            continue
                        k, left = fit((P, Q), y)
                        if min(k[0], k[1]) > .12 and left < .3 and min(fit((P,), y)[1], fit((Q,), y)[1]) > left + .2 and (best is None or left < best[0]):
                            best = left, a, b, k
                if best:
                    mixed[i] = best
            runs = [i for i in sorted(mixed)]
            if not runs or runs[-1] - runs[0] != len(runs) - 1 or len(runs) > most or not runs[0] - 1 <= t <= runs[-1] + 1:
                continue
            a, b = runs[0] - 1, runs[-1] + 1
            ks = [mixed[i][3] for i in runs]
            shares = [float(k[1] / (k[0] + k[1])) for k in ks]
            p.end = q.start = (a + b + 1) // 2
            out.append((a, b, shares, float(np.mean([k[0] + k[1] for k in ks])), float(np.mean([k[2] for k in ks]) / 255)))
    return out


def settle(V, s):
    """Which stretches of a joined shot are the changed ones, and by how much on each frame. The longest look is taken as the real one."""
    marks = sorted({s.start, s.end, *(t for a, b, _ in s.treated for t in (a, b))})
    colour = {a: c for a, _, c in s.treated if c is not None}
    runs = [(a, b) for a, b in zip(marks, marks[1:])]
    main = max((r for r in runs if r[0] not in colour), key=lambda r: r[1] - r[0], default=runs[-1])
    out = []
    for a, b in runs:
        if (a, b) == main:
            continue
        near = min(max(a, main[0]), main[1] - 1)
        if a in colour:
            m = [0, 0, 0, round(float(colour[a][2] / 255), 4), 0, 0, 0, round(float(colour[a][1] / 255), 4), 0, 0, 0, round(float(colour[a][0] / 255), 4)]
            out.append((a, b, [m] * (b - a)))
            continue
        fit = [recolour(s.view(V, near), s.view(V, t)) for t in range(a, b)]
        if np.mean([f[2] for f in fit]) > .03:
            out.append((a, b, [f[0] for f in fit]))
    return out


# ---------- solid shapes ----------

def fills(V, H, shot, fps):
    """Parts of a picture painted in one strong colour: a person as a glowing outline, a building flashing white."""
    out, open_ = [], []
    x0, y0, x1, y1 = shot.box
    area = (x1 - x0) * (y1 - y0)
    for t in range(shot.start, shot.end):
        f = V[t, y0:y1, x0:x1]
        soft = cv2.blur(f, (5, 5)).astype(np.float32)
        rough = cv2.blur(np.abs(f.astype(np.float32) - soft).max(2), (5, 5))
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        loud = (rough < 5) & ((hsv[..., 1] > 150) & (hsv[..., 2] > 200) | (hsv[..., 1] < 22) & (hsv[..., 2] > 243))
        k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(loud.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        now = []
        for i in range(1, k):
            if not .003 * area < st[i, 4] < .6 * area:
                continue
            m = lab == i
            c = np.median(f[m], 0)
            m = cv2.morphologyEx((np.abs(f.astype(np.float32) - c).max(2) < 46).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            _, l2 = cv2.connectedComponents(m)
            hit = np.bincount(l2[lab == i], minlength=2)
            hit[0] = 0
            m = l2 == hit.argmax()
            if not .003 * area < m.sum() < .6 * area:
                continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if ring.any() and np.abs(np.median(f[ring].astype(np.float32), 0) - c).max() < 40:
                continue
            now.append((c, m))
        for c, m in now:
            hit = next((o for o in open_ if o["end"] >= t - 1 and np.abs(o["color"] - c).max() < 40 and (o["mask"] & m).sum() > .4 * min(o["mask"].sum(), m.sum())), None)
            if hit:
                hit["end"], hit["mask"] = t + 1, m
                hit["masks"][t] = m
            else:
                open_.append({"start": t, "end": t + 1, "color": c.astype(np.float32), "mask": m, "masks": {t: m}, "box": shot.box})
    big = [o for o in open_ if np.mean([m.mean() for m in o["masks"].values()]) > .006 and o["end"] - o["start"] >= 4]
    colourful = max((sum(o["start"] <= t < o["end"] for o in big) for t in range(shot.start, shot.end)), default=0) > 2  # a scene full of flat colours is just that
    for o in open_:
        a = o["start"]
        if colourful or np.mean([m.mean() for m in o["masks"].values()]) < .006:
            continue
        long = o["end"] - a
        # A lamp or a white wall is there from the first frame to the last. A painted shape arrives on its own, or is far too even and vivid to be real.
        sudden = a > shot.start + 1 and like(V[a - 1, y0:y1, x0:x1][o["masks"][a]][:, None], V[a, y0:y1, x0:x1][o["masks"][a]][:, None]) < .5 and np.abs(V[a - 1, y0:y1, x0:x1][o["masks"][a]].astype(np.float32).mean(0) - o["color"]).max() > 45
        m = o["masks"][sorted(o["masks"])[len(o["masks"]) // 2]]
        ys, xs = np.nonzero(m)
        shaped = m.sum() < .8 * (np.ptp(ys) + 1) * (np.ptp(xs) + 1)  # a person or a palm; not a painted wall or a sign
        grown_ = m.sum() > .3 * max(q.sum() for q in o["masks"].values())
        sudden = sudden and o["masks"][a].sum() > .4 * m.sum() and grown_
        vivid = shaped and o["color"].max() - o["color"].min() > 150 and np.mean([m.mean() for m in o["masks"].values()]) > .02 and long > .8 * (shot.end - shot.start)
        if (sudden and long < 1.5 * fps) or vivid and long >= 3:
            out.append(o)
    return out


# ---------- marks that stay while pictures change ----------

def marks(reel, shots_at, n, canvas, long=720):
    """Lettering, lines and small signs fixed on the screen: what stays put while the pictures under it change."""
    take = np.unique(np.linspace(0, n - 1, min(n, 110)).astype(int))
    want, frames = set(take.tolist()), []
    k = min(1.0, long / max(reel.w, reel.h))
    size = media.even(reel.w * k), media.even(reel.h * k)
    for t, f in enumerate(media.read_frames(reel.info, *size, reel.info["fps"])):
        if t in want:
            g = f.astype(np.float32) @ INK
            frames.append((g - cv2.blur(g, (13, 13))).astype(np.float16))
    P = np.stack(frames)
    w, h = size
    pictures = np.stack([cv2.resize(shots_at(t).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) for t in take]).astype(np.int32)
    found = np.zeros((h, w), np.float32)
    spans = [(a, b) for parts in (1, 2, 3, 5, 8) for a, b in zip(np.linspace(0, len(take), parts + 1).astype(int), np.linspace(0, len(take), parts + 1).astype(int)[1:])]
    for a, b in spans:
        if b - a < 8:
            continue
        Q = P[a:b].astype(np.float32)
        mid = np.median(Q, 0)
        steady = ((np.abs(Q - mid) < .45 * np.abs(mid) + 5) & (np.sign(Q) == np.sign(mid))).mean(0)
        change = (np.diff(pictures[a:b], axis=0) != 0).sum(0)
        hit = (np.abs(mid) > 11) & (steady > .78) & (change >= 4)
        found = np.where(hit & (np.abs(mid) > np.abs(found)), mid, found)
    m = (found != 0).astype(np.uint8)
    m[:int(canvas[1] * h) + 3], m[int((canvas[1] + canvas[3]) * h) - 3:], m[:, :int(canvas[0] * w) + 3], m[:, int((canvas[0] + canvas[2]) * w) - 3:] = 0, 0, 0, 0
    out = []
    # Long thin lines first; they would otherwise tie separate marks together.
    for wide, kernel in ((True, (1, int(.12 * w))), (False, (int(.12 * h), 1))):
        long_ = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 25) if wide else (25, 1), np.uint8)), cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        k_, lab, st, _ = cv2.connectedComponentsWithStats(long_)
        for i in range(1, k_):
            x, y, bw, bh, a = st[i]
            if (bh if wide else bw) <= .012 * max(w, h):
                out.append({"kind": "line", "box": [x / w, y / h, bw / w, bh / h], "ink": float(np.median(found[lab == i][found[lab == i] != 0])) if (found[lab == i] != 0).any() else 0, "px": lab == i})
                m[cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    k_, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, max(5, int(.014 * w))), np.uint8)))
    for i in range(1, k_):
        here = (lab == i) & (m > 0)
        if here.sum() < 14:
            continue
        ys, xs = np.nonzero(here)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if y1 - y0 < 4 or x1 - x0 < 4 or (x1 - x0) * (y1 - y0) > .3 * w * h:
            continue
        out.append({"kind": "mark", "box": [float(x0 / w), float(y0 / h), float((x1 - x0) / w), float((y1 - y0) / h)], "ink": float(np.median(found[here])), "px": here})
    for o in out:
        px, model = o.pop("px"), None
        model = found[px]
        s = P[:, px].astype(np.float32)
        near = (s * model).sum(1) / np.maximum((model ** 2).sum(), 1e-6)
        agree = (np.sign(s) == np.sign(model)).mean(1)
        on = (near > .45) & (agree > .72)
        on = np.convolve(np.pad(on.astype(int), 1, "edge"), [1, 1, 1], "valid") >= 2
        runs, a = [], None
        for i, v in enumerate([*on, False]):
            if v and a is None:
                a = i
            if not v and a is not None:
                runs.append((a, i))
                a = None
        a, b = max(runs, key=lambda r: r[1] - r[0], default=(0, 0))
        o["start"], o["end"] = (int(take[a]), int(take[b]) if b < len(take) else n) if b > a else (0, 0)
        o["strength"] = round(float(np.median(near[on])) if on.any() else 0, 2)
    keep = []
    for o in out:
        o["box"] = [round(float(v), 5) for v in o["box"]]
        cx, cy = int((o["box"][0] + o["box"][2] / 2) * w), int((o["box"][1] + o["box"][3] / 2) * h)
        during = (take >= o["start"]) & (take < o["end"])
        if o["end"] - o["start"] >= max(6, .08 * n) and len(set(pictures[during, min(cy, h - 1), min(cx, w - 1)].tolist()) - {0}) >= 3:
            keep.append(o)
    return keep


# ---------- how a shot moves ----------

def camera(V, box, a, b):
    """Shift, turn and scale of the picture on every frame since frame a, inside a window. None when nothing can be followed."""
    x0, y0, x1, y1 = box
    path, M = [np.eye(3)], np.eye(3)
    before = layout.flat(V[a, y0:y1, x0:x1])
    lost = 0
    for t in range(a + 1, b):
        g = layout.flat(V[t, y0:y1, x0:x1])
        p = cv2.goodFeaturesToTrack(before, 160, .01, 7)
        step = None
        if p is not None and len(p) >= 8:
            q, ok, _ = cv2.calcOpticalFlowPyrLK(before, g, p, None, winSize=(21, 21), maxLevel=3)
            ok = ok.ravel() > 0
            if ok.sum() >= 8:
                step, good = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.0)
                if step is not None and good.sum() < max(8, .35 * ok.sum()):
                    step = None
        lost += step is None
        M = (np.vstack([step, [0, 0, 1]]) if step is not None else np.eye(3)) @ M
        path.append(M.copy())
        before = g
    return path if lost < .3 * (b - a) + 1 else None


def simplify(keys, tolerance):
    """Fewest keys whose straight lines stay within tolerance of every sample. keys: [[frame, [numbers]]]."""
    if len(keys) < 3:
        return keys
    T, Y = np.float64([k[0] for k in keys]), np.float64([k[1] for k in keys])
    keep = {0, len(keys) - 1}
    todo = [(0, len(keys) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        line = Y[a] + (Y[b] - Y[a]) * ((T[a:b + 1] - T[a]) / (T[b] - T[a]))[:, None]
        d = (np.abs(Y[a:b + 1] - line) / tolerance).max(1)
        i = int(d.argmax())
        if d[i] > 1:
            keep.add(a + i)
            todo += [(a, a + i), (a + i, b)]
    return [keys[i] for i in sorted(keep)]


def boxes_over_time(path, a, tolerance=.004):
    """Keys for a moving box, held where the reference holds it (steps are kept as steps)."""
    ts, full, last = sorted(path), [], None
    for t in range(ts[0], ts[-1] + 1):
        last = path.get(t, last)
        full.append([t - a, [float(v) for v in last]])
    steps = [full[0]]
    for k in full[1:]:
        if np.abs(np.subtract(k[1], steps[-1][1])).max() > tolerance / 2:
            steps.append(k)
    tidy = lambda keys: [[t, [round(v, 5) for v in b]] for t, b in keys]
    if len(steps) == 1:
        return tidy(steps)[0][1]
    if len(steps) > 2 and np.median(np.diff([k[0] for k in steps])) >= 2:  # moves only every few frames
        return {"keys": tidy(steps), "ease": "hold"}
    return {"keys": tidy(simplify(full, tolerance))}


def movement(V, shot, fps):
    """What the edit itself does to a shot: a zoom, a shake, a freeze or a change of speed. Ordinary camera work is left to the user's own clips."""
    a, b = shot.start, shot.end
    out = {}
    if b - a < 5:
        return out
    x0, y0, x1, y1 = shot.box
    w, h = x1 - x0, y1 - y0
    path = camera(V, shot.box, a, b)
    if path:
        mid = np.float64([w / 2, h / 2, 1])
        at = np.array([(M @ mid)[:2] - mid[:2] for M in path]) / (w, h)
        grow = np.array([layout.size_of(M) for M in path])
        turn = np.array([layout.turn_of(M) for M in path])
        k = min(7, (b - a) // 2 * 2 - 1)
        smooth = lambda v: np.convolve(np.pad(v, k // 2, "edge"), np.ones(k) / k, "valid")
        jit = np.stack([at[:, 0] - smooth(at[:, 0]), at[:, 1] - smooth(at[:, 1]), (turn - smooth(turn)) / 100], 1)
        flips = np.mean(np.sign(np.diff(at[:, 0])[1:]) != np.sign(np.diff(at[:, 0])[:-1])) if b - a > 6 else 0
        rms = np.sqrt((jit ** 2).mean(0))
        if rms[:2].max() > .006 and flips > .3:
            out["shake"] = {"x": round(float(rms[0] * 1.7), 4), "y": round(float(rms[1] * 1.7), 4), "rotate": round(float(rms[2] * 170), 2), "every": 1 if flips > .55 else 2, "seed": 1}
        total = math.log(max(grow[-1], 1e-3))
        steady = np.mean(np.sign(np.diff(smooth(np.log(np.maximum(grow, 1e-3))))) == np.sign(total)) if total else 0
        if abs(total) > math.log(1.1) and steady > .8:
            g = grow / grow.min()
            keys = simplify([[i, [round(float(v), 4)]] for i, v in enumerate(smooth(g) if b - a > 9 else g)], .02)
            out["scale"] = {"keys": [[i, v[0]] for i, v in keys]}
    # Stillness inside a moving shot is a freeze.
    blocks = lambda t: cv2.resize(cv2.absdiff(V[t, y0:y1, x0:x1], V[t - 1, y0:y1, x0:x1]).max(2), (12, 12), interpolation=cv2.INTER_AREA)
    still = np.array([float(np.percentile(blocks(t), 70)) for t in range(a + 1, b)])  # something small may change over a frozen picture
    quiet = still < max(.6, .12 * np.median(still[still > .6]) if (still > .6).any() else 0)
    if .1 < quiet.mean() < .95:
        runs, s = [], None
        for i, q in enumerate([*quiet, False]):
            if q and s is None:
                s = i
            if not q and s is not None:
                if i - s >= max(4, .15 * fps):
                    runs.append((s, i))
                s = None
        if runs:
            keys, at_, last = [[0, 0]], 0, 0
            for s, e in runs:
                at_ += s - last
                if s:
                    keys.append([s, at_])
                keys.append([e, at_])
                last = e
            keys.append([b - a, at_ + b - a - last])
            out["time"] = {"keys": [k for i, k in enumerate(keys) if i == 0 or k[0] > keys[i - 1][0]]}
    elif path and "shake" not in out and b - a >= 12:
        pace = np.array([np.hypot(*(B @ np.linalg.inv(A) @ [w / 2, h / 2, 1] - [w / 2, h / 2, 1])[:2]) for A, B in zip(path, path[1:])])
        pace = np.convolve(np.pad(pace, 2, "edge"), np.ones(5) / 5, "valid")
        lo, hi = np.percentile(pace, 12), np.percentile(pace, 88)
        order = abs(np.corrcoef(pace, np.arange(len(pace)))[0, 1]) if pace.std() > 1e-6 else 0
        if lo > .15 and hi / lo > 3 and order > .6:  # steadily faster or slower
            v = np.clip(pace / np.median(pace), .25, 4)
            where = np.r_[0, np.cumsum(v)]
            out["time"] = {"keys": [[i, k[0]] for i, k in simplify([[i, [round(float(x), 2)]] for i, x in enumerate(where)], 1.0)]}
    return out


# ---------- the whole reel ----------

class Draft:
    """Collects layers, slots and words while a reel is read."""

    def __init__(self, reel):
        self.reel, self.slots, self.parts, self.words, self.notes, self.looks, self.views = reel, {}, {}, {}, [], {}, {}
        self.windows = []  # (frame, box in shares of the whole picture, what it is): what the recipe has to account for

    def slot(self, start, end, shape, view, **needs):
        name = f"s{len(self.slots) + 1}"
        self.slots[name] = {"start": int(start), "frames": int(end - start), "shape": round(float(shape), 3), **needs}
        self.looks[name], self.views[name] = tiny(view, 64).astype(np.uint8), np.array(view)
        return name


def read_part(draft, box, start, end, depth=0, whole=False):
    """Layers for one part of the picture over frames start..end. Positions come out as shares of that part, frames counted from `start`."""
    reel = draft.reel
    V = reel.part(box, start, end)
    if depth == 0 and not whole:
        reel.n = len(V)
    n, h, w = V.shape[:3]
    R, held, _ = layout.changes(V)
    H = layout.hard(R)
    whole_change = H.mean((1, 2))
    aspect = box[2] * reel.w / (box[3] * reel.h)
    owner = np.zeros((n, 45, 80), np.int32)  # which picture covers what, for telling marks from scenery

    def own(name, a, b, bx):
        x0, y0, x1, y1 = bx
        owner[a:b, int(y0 / h * 45):max(int(y0 / h * 45) + 1, round(y1 / h * 45)), int(x0 / w * 80):max(int(x0 / w * 80) + 1, round(x1 / w * 80))] = int(name[1:])
    nested = layout.nests(V, held, H) if min(h, w) > 60 else []
    nested = nested if len(nested) >= 2 or nested and nested[0]["path"][min(nested[0]["path"])][2] < .9 and len(nested[0]["path"]) > 3 else []
    layers = []
    if nested:
        layers += read_nest(draft, V, H, held, nested, aspect, start, own)
        for q in nested:
            t = max(q["path"])
            p = q["path"][t]
            draft.windows.append((start + t, [box[0] + p[0] * box[2], box[1] + p[1] * box[3], p[2] * box[2], p[3] * box[3]], "a picture inside a picture"))
        return layers, owner, V
    if depth == 0 and not whole:
        front = in_front(V, layout.insets(V, H))
        if front:
            at = 0
            for q in [*front, None]:
                stop = q["start"] if q else n
                if stop - at >= 1:
                    some, theirs, _ = read_part(draft, box, start + at, start + stop, depth, whole=stop - at < 8)
                    for s in some:
                        s["span"] = [s["span"][0] + at, s["span"][1] + at]
                    layers += some
                    owner[at:stop] = theirs
                if q:
                    layers += inset_layers(draft, V, q, start, aspect, own)
                    at = q["end"]
            return layers, owner, V
    cards = layout.leaning(V, H) if depth == 0 and not whole else []
    for t in range(n) if cards else ():  # what goes on in and around them is not the picture underneath
        here = np.any([c["place"] for c in cards if c["start"] - 2 <= t <= c["end"] + 1] or [np.zeros(H.shape[1:], bool)], 0)
        here = cv2.dilate(here.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        H[t][here] = (~here).any() and H[t][~here].mean() > .5
    standing = layout.always_split(V, H) + layout.grid_boxes(V, held)
    found = layout.recurring(V, layout.patches(H), H, held) + standing
    X, Y, inner = layout.lines(V, found)
    X, Y = layout.real_lines(V, H, X, Y, standing)
    parts = layout.chapters(V, H, X, Y) if whole is False and not cards else [0, n]
    if len(parts) > 2:  # the picture is divided only for part of the time
        for a, b in zip(parts, parts[1:]):
            some, theirs, _ = read_part(draft, box, start + a, start + b, depth, whole=True)
            for q in some:
                q["span"] = [q["span"][0] + a, q["span"][1] + a]
            layers += some
            owner[a:b] = theirs
        return layers, owner, V
    whole_ = lambda b: [box[0] + b[0] / w * box[2], box[1] + b[1] / h * box[3], (b[2] - b[0]) / w * box[2], (b[3] - b[1]) / h * box[3]]
    mixes = layout.blends(V)
    passes = [q for q in (layout.wipes(V, R, H) if depth == 0 else []) if not any(q[0] < b and q[1] > a for a, b, _ in mixes)]
    cuts = [(a + b + 1) // 2 for a, b, *_ in mixes + passes]
    for a, b, *_ in mixes + passes:
        H[a + 1:b + 1] = False
    pieces = layout.pieces(V, H, X, Y, cuts)
    shots = [Shot(p, p.box(X, Y), (X, Y)) for p in pieces]
    alone = {}
    if inner and depth < 2 and min(box[2], box[3]) > .2:  # parts of the picture that are divided again on their own
        for r in range(len(Y) - 1):
            for c in range(len(X) - 1):
                cell = X[c], Y[r], X[c + 1], Y[r + 1]
                if sum(q[4] for q in inner if q[0] >= cell[0] - 5 and q[1] >= cell[1] - 5 and q[2] <= cell[2] + 5 and q[3] <= cell[3] + 5) >= 2:
                    alone[r, c] = cell
    kept, regions, busy = [], {}, np.zeros(n, bool)
    for s in shots:
        home = next((k for k in alone if set(s.cells) == {k}), None)
        if home:
            regions.setdefault(home, []).append(s)
        else:
            kept.append(s)
    for (r, c), group in regions.items():
        group.sort(key=lambda s: s.start)
        a, b = group[0].start, max(s.end for s in group)
        x0, y0, x1, y1 = alone[r, c]
        if b - a < 12:
            kept += group
            continue
        busy[a:b] = True
        sub = [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]
        children, _, _ = read_part(draft, [box[0] + sub[0] * box[2], box[1] + sub[1] * box[3], sub[2] * box[2], sub[3] * box[3]], start + a, start + b, depth + 1)
        layers.append({"kind": "group", "id": f"cell_{r + 1}_{c + 1}", "span": [a, b], "box": [round(v, 5) for v in sub], "children": children})
        for q in children:
            if q["kind"] == "media":
                own(q["slot"], a + q["span"][0], a + q["span"][1], (x0, y0, x1, y1))
    shots = string_together(V, kept, reel.fps, set(cuts))
    mixes = mixes + flashes_over(V, shots, mixes)
    for s in shots:
        layers += shot_layers(draft, V, H, s, start, aspect, reel.fps, depth, own)
        busy[s.start:s.end] |= len(s.cells) < (len(X) - 1) * (len(Y) - 1)
    for a, b, *_ in passes:
        busy[a:b + 1] = True
    for c in cards:
        busy[c["start"]:c["end"]] = True
    if depth == 0 or h * w > 40000:
        for m in layout.movers(V, held, busy, cuts=[t for t in range(1, n) if whole_change[t] > .8]):
            layers.append(moving_window(draft, V, m, start, aspect, own))
            draft.windows += [(start + t, whole_(m["path"][t]), "a moving window") for t in list(m["path"])[1::4]]
        layers = [q for q in layers if not str(q.get("id", "")).startswith("fill") or not carried_in(draft, q, layers, w, h, start)]
    soften(draft, layers, mixes, start)
    uncover(draft, layers, passes, start, w, h)
    for c in cards:
        layers += card_layers(draft, V, c, start, aspect)
    return layers, owner, V


def carried_in(draft, fill, layers, w, h, start):
    """A coloured thing that arrives with a moving window belongs to the picture in it."""
    masks, hits = draft.masks.get(fill["id"], {}), []
    for t, m in masks.items():
        ys, xs = np.nonzero(m)
        cx, cy = xs.mean() / m.shape[1], ys.mean() / m.shape[0]
        inside = False
        for q in layers:
            box = q.get("box") if scene.moving(q.get("box")) else ((q.get("mask") or {}).get("node") or {}).get("box")
            if q["kind"] == "media" and scene.moving(box) and q["span"][0] <= t - start < q["span"][1]:
                b = scene.at(box, t - start - q["span"][0])
                inside |= b[0] < cx < b[0] + b[2] and b[1] < cy < b[1] + b[3]
        hits.append(inside)
    if hits and np.mean(hits) > .6:
        draft.masks.pop(fill["id"], None)
        draft.notes = [q for q in draft.notes if not (q["what"] == "fill" and q["frames"][0] == start + fill["span"][0] and q["frames"][1] == start + fill["span"][1])]
        return True
    return False


def shares(b, w, h):
    return [round(b[0] / w, 5), round(b[1] / h, 5), round((b[2] - b[0]) / w, 5), round((b[3] - b[1]) / h, 5)]


def shot_layers(draft, V, H, s, start, aspect, fps, depth, own):
    n, h, w = V.shape[:3]
    box = shares(s.box, w, h)
    shape = aspect * box[2] / max(box[3], 1e-6)
    mid = (s.start + s.end) // 2
    calm = next((t for t in (mid, s.end - 1, s.start) if not any(a <= t < b for a, b, _ in s.treated)), mid)
    big = (s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) > .2 * w * h or depth
    c = plain(s.view(V, calm))
    span = [int(s.start), int(s.end)]
    if c is not None and all(plain(s.view(V, t)) is not None for t in range(s.start, s.end)):
        return [{"kind": "paint", "fill": hexed(c), "span": span, "box": box}]
    name = draft.slot(start + s.start, start + s.end, shape, s.view(V, calm))
    own(name, s.start, s.end, s.box)
    node = {"kind": "media", "slot": name, "span": span, "box": box}
    if big and s.steady:
        node.update(movement(V, s, fps))
    if "scale" in node or "shake" in node:  # the window stays put while the picture moves in it
        inside = {k: node.pop(k) for k in ("scale", "shake") if k in node}
        inner = {"kind": "media", "slot": name, **inside, **({"time": node.pop("time")} if "time" in node else {})}
        if "shake" in inside:
            edge = 1 + 2.2 * max(inside["shake"]["x"], inside["shake"]["y"]) + abs(inside["shake"]["rotate"]) * .02
            inner["scale"] = {"keys": [[k[0], round(k[1] * edge, 4)] for k in inside["scale"]["keys"]]} if "scale" in inside else round(edge, 4)
        node = {"kind": "group", "span": span, "box": box, "children": [inner]}
    if not s.steady:
        X, Y = s.spots
        x0, y0, x1, y1 = s.box
        tiles = [{"kind": "paint", "span": [int(a - s.start), int(b - s.start)], "box": shares((X[c] - x0, Y[r] - y0, X[c + 1] - x0, Y[r + 1] - y0), x1 - x0, y1 - y0)} for (r, c), (a, b) in sorted(s.cells.items())]
        node["mask"] = {"node": {"kind": "group", "children": tiles}}
    if s.treated:
        node["filters"] = [{"type": "matrix", "m": ms[0] if len({tuple(m) for m in ms}) == 1 else {"keys": [[i, m] for i, m in enumerate(ms)], "ease": "hold"}, "span": [int(a - s.start), int(b - s.start)]} for a, b, ms in s.treated]
    out = [node]
    for q in s.inserts:
        c = plain(q.view(V, q.start))
        if c is not None:
            out.append({"kind": "paint", "fill": hexed(c), "span": [int(q.start), int(q.end)], "box": box})
            continue
        extra = draft.slot(start + q.start, start + q.end, shape, q.view(V, q.start))
        out.append({"kind": "media", "slot": extra, "span": [int(q.start), int(q.end)], "box": box})
    if s.steady and big:
        for f in fills(V, H, s, fps):
            who = next_person(draft, s, f, name)
            glow = halo(V, f)
            fill = {"kind": "paint", "id": f"fill_{start + f['start']}", "fill": hexed(f["color"]), "span": [int(f["start"]), int(f["end"])], "box": box, "mask": {"person": who}, "note": "a shape filled with one colour"}
            if glow:
                fill["filters"] = [{"type": "glow", "by": glow, "amount": .9}]
            if who in draft.slots:
                draft.slots[who]["person"] = True
            draft.notes.append({"what": "fill", "frames": [int(start + f["start"]), int(start + f["end"])], "area": round(float(np.mean([m.mean() for m in f["masks"].values()])), 3)})
            draft.masks = getattr(draft, "masks", {})
            draft.masks[fill["id"]] = {t + start: m for t, m in f["masks"].items()}
            out.append(fill)
    return out


def next_person(draft, s, f, name):
    """A shape that ends with its shot announces the next one; otherwise it belongs to this one."""
    return f"s{int(name[1:]) + 1}?" if f["end"] >= s.end - 1 and f["end"] - f["start"] < .5 * (s.end - s.start) else name


def halo(V, f):
    """Width of the soft light around a filled shape, as a share of its window's height."""
    x0, y0, x1, y1 = f["box"]
    t = sorted(f["masks"])[len(f["masks"]) // 2]
    m = f["masks"][t].astype(np.uint8)
    img = V[t, y0:y1, x0:x1].astype(np.float32)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    hue = f["color"] - f["color"].mean()
    if np.abs(hue).max() < 25:
        return None
    pull = (img - img.mean(2, keepdims=True)) @ (hue / np.linalg.norm(hue))
    far = np.median(pull[(d > 14) & (d < 22)]) if ((d > 14) & (d < 22)).any() else 0
    near = np.median(pull[(d > 1.5) & (d < 4)]) if ((d > 1.5) & (d < 4)).any() else 0
    return round(5 / (y1 - y0), 4) if near - far > 18 else None


def in_front(V, found):
    """Join stretches of one sharp picture before a soft one that are only parted by a flash or another change of colour."""
    out = []
    for q in found:
        q["treated"] = []
        p = out[-1] if out else None
        if p and 0 <= q["start"] - p["end"] <= 12 and np.abs(np.subtract(p["path"][max(p["path"])], q["path"][min(q["path"])])).max() < .04 * max(V.shape[1:3]):
            a, b = V[p["end"] - 1], V[q["start"]]
            if like(a, b) > .8 or recolour(a, b)[1] > .8 and like(a, b) > .5:
                spans = [(p["end"], q["start"])] if q["start"] > p["end"] else [(q["start"], q["end"])]
                if q["start"] > p["end"] or recolour(a, b)[2] > .035:
                    p["treated"] += [(s, e, [recolour(a if s == p["end"] else V[t - 1], V[t])[0] for t in range(s, min(e, s + 1))]) for s, e in spans]
                p["path"].update(q["path"])
                p["end"] = q["end"]
                continue
        out.append(q)
    return out


def inset_layers(draft, V, q, start, aspect, own):
    """A window in front of a softened picture: usually the same footage twice."""
    n, h, w = V.shape[:3]
    a, b = q["start"], q["end"]
    path = {t: [p[0] / w, p[1] / h, (p[2] - p[0]) / w, (p[3] - p[1]) / h] for t, p in q["path"].items()}
    x0, y0, x1, y1 = (int(round(v)) for v in q["path"][q["at"]])
    size = path[q["at"]]
    name = draft.slot(start + a, start + b, aspect * size[2] / max(size[3], 1e-6), V[q["at"], y0 + 2:y1 - 2, x0 + 2:x1 - 2])
    behind = name if q["own"] else draft.slot(start + a, start + b, aspect, V[q["at"]])
    own(name, a, b, (0, 0, w, h))
    light = [{"type": "matrix", "m": ms[0], "span": [int(s - a), int(e - a)]} for s, e, ms in q["treated"]]
    draft.windows += [(start + t, path[t], "a window before a soft picture") for t in list(path)[2::6] if path[t][2] * path[t][3] < .9]
    draft.notes.append({"what": "window before a soft copy of itself" if q["own"] else "window before a soft picture", "frames": [int(start + a), int(start + b)]})
    span = [int(a), int(b)]
    front = {"kind": "media", "slot": name, "span": span, "box": boxes_over_time(path, a)}
    if light:
        front["filters"] = light
    return [{"kind": "media", "slot": behind, "span": span, "box": [0, 0, 1, 1], "filters": [{"type": "blur", "by": q["blur"]}, *light]}, front]


def moving_window(draft, V, m, start, aspect, own):
    n, h, w = V.shape[:3]
    a, b = m["start"], m["end"]
    path = {t: [p[0] / w, p[1] / h, (p[2] - p[0]) / w, (p[3] - p[1]) / h] for t, p in m["path"].items()}
    keys = boxes_over_time(path, a)
    t = max(path, key=lambda t: path[t][2] * path[t][3])
    x0, y0, x1, y1 = (int(round(v)) for v in m["path"][t])
    pic = V[t, max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    name = draft.slot(start + a, start + b, aspect * path[t][2] / max(path[t][3], 1e-6), pic)
    along = m["along"]
    draft.notes.append({"what": "moving window", "frames": [start + a, start + b], "shape": m["shape"], "picture_moves_with_it": along})
    round_ = {"kind": "paint", "shape": "ellipse"}
    if along:
        node = {"kind": "media", "slot": name, "span": [a, b], "box": keys}
        if m["shape"] == "ellipse":
            node["mask"] = {"node": round_}
        return node
    return {"kind": "media", "slot": name, "span": [a, b], "mask": {"node": {"kind": "paint", "shape": m["shape"], "box": keys}}}


def read_nest(draft, V, H, held, nested, aspect, start, own):
    """Pictures that shrink into the next picture, which carries them along: parts that hold each other."""
    n, h, w = V.shape[:3]
    layers, before = [], None

    def picture(a, b, at, hide=None):
        name = draft.slot(start + a, start + b, aspect, V[min(at, n - 1)], still=True)
        if hide:
            draft.slots[name]["keep_clear"] = [round(v, 4) for v in hide]
        return name
    first = nested[0]["start"]
    if first > 0:
        name = picture(0, first, first // 2)
        draft.parts["card1"] = [{"kind": "media", "slot": name, "time": 0}]
        layers.append({"kind": "use", "part": "card1", "span": [0, first]})
        own(name, 0, first, (0, 0, w, h))
        before = "card1"
    for i, q in enumerate(nested):
        a, b, path = q["start"], q["end"], q["path"]
        final = path[max(path)]
        name = picture(a, b, max(path), final)
        own(name, a, b, (0, 0, w, h))
        part = f"card{len(draft.parts) + 1}"
        draft.parts[part] = [{"kind": "media", "slot": name, "time": 0}] + ([{"kind": "use", "part": before, "box": [round(v, 5) for v in final]}] if before else [])
        # The whole of the new picture moves so that the former one, sitting at its final place inside it, passes through the measured boxes.
        keys = {}
        for t, p in path.items():
            kx, ky = p[2] / final[2], p[3] / final[3]
            keys[t] = [p[0] - final[0] * kx, p[1] - final[1] * ky, kx, ky]
        layers.append({"kind": "use", "part": part, "span": [int(a), int(b)], "box": boxes_over_time(keys, a)})
        before = part
    return layers


def card_layers(draft, V, c, start, aspect):
    """A picture lying at an angle, with its paper frame when it has one."""
    n, h, w = V.shape[:3]
    a, b = c["start"], c["end"]
    cx, cy, cw, ch, _ = c["calm"]
    sure = max(c["at"]) if not c["cuts"] else c["cuts"][0] - 1
    look = min((t for t in c["at"] if t <= sure), key=lambda t: float(np.abs(np.subtract(c["at"][t], c["calm"])).sum()))
    level = lambda t: cv2.getRectSubPix(cv2.warpAffine(V[t], cv2.getRotationMatrix2D((c["at"].get(t, c["calm"])[0], c["at"].get(t, c["calm"])[1]), c["calm"][4], 1), (w, h)), (max(8, int(cw)), max(8, int(ch))), tuple(float(v) for v in c["at"].get(t, c["calm"])[:2]))
    pic = level(look).astype(np.float32)
    H_, W_ = pic.shape[:2]
    e = max(2, round(.02 * min(H_, W_)))
    paper = np.median(np.concatenate([pic[e, W_ // 8:-W_ // 8], pic[-1 - e, W_ // 8:-W_ // 8], pic[H_ // 8:-H_ // 8, e], pic[H_ // 8:-H_ // 8, -1 - e]]), 0)
    flat_ = np.abs(pic - paper).max(2) < 30
    row, col = flat_[:, W_ // 8:-W_ // 8].mean(1) > .85, flat_[H_ // 8:-H_ // 8].mean(0) > .85
    run = lambda v: int(np.argmin(v[e:])) + e if v[e] and not v[e:].all() else 0
    sides = [run(col) / W_, run(row) / H_, run(col[::-1]) / W_, run(row[::-1]) / H_]
    framed = min(sides) > .012 and max(sides) < .35
    inner = [round(sides[0], 4), round(sides[1], 4), round(1 - sides[0] - sides[2], 4), round(1 - sides[1] - sides[3], 4)] if framed else [0, 0, 1, 1]
    x0, y0, x1, y1 = int(inner[0] * W_), int(inner[1] * H_), int((inner[0] + inner[2]) * W_), int((inner[1] + inner[3]) * H_)
    edges, children = [a, *c["cuts"], b], [{"kind": "paint", "fill": hexed(paper)}] if framed else []
    for p, q in zip(edges, edges[1:]):
        name = draft.slot(start + p, start + q, cw * inner[2] / max(ch * inner[3], 1e-6), level(min(max((p + q) // 2, look if p <= look < q else p), n - 1))[y0:y1, x0:x1])
        children.append({"kind": "media", "slot": name, "span": [int(p - a), int(q - a)], "box": inner})
    path = {t: [(v[0] - cw / 2) / w, (v[1] - ch / 2) / h, cw / w, ch / h] for t, v in c["at"].items() if a <= t < b}
    node = {"kind": "group", "id": f"card_{start + a}", "span": [int(a), int(b)], "box": boxes_over_time(path, a), "rotate": round(c["turn"], 1), "children": children}
    draft.notes.append({"what": "leaning card", "frames": [int(start + a), int(start + b)]})
    return [node]


def uncover(draft, layers, passes, start, w, h):
    """Where the next picture is uncovered by a circle that opens or a border that passes over, start it early behind that shape."""
    for a, b, kind, where, reach in passes:
        t = (a + b + 1) // 2
        before = [l for l in layers if l.get("span", [0, 0])[1] == t and l["kind"] in ("media", "group")]
        after = [l for l in layers if l.get("span", [0])[0] == t and l["kind"] in ("media", "group") and not l.get("mask")]
        if not before or len(after) != 1:
            continue
        q, shift = after[0], t - a
        for p in before:
            p["span"] = [p["span"][0], b]
        q["span"] = [a, q["span"][1]]
        for f in q.get("filters", ()):
            if "span" in f:
                f["span"] = [f["span"][0] + shift, f["span"][1] + shift]
        slot = draft.slots.get(q.get("slot") or (q.get("children") or [{}])[0].get("slot"))
        if slot:
            slot["start"] -= shift
            slot["frames"] += shift
        for inner in (q, *q.get("children", ())):  # growth seen while the picture was still being uncovered was the opening, not the picture
            ks = inner["scale"].get("keys") if isinstance(inner.get("scale"), dict) else None
            if ks and abs(scene.at(inner["scale"], b - t) - ks[0][1]) > .4 * abs(ks[-1][1] - ks[0][1]):
                inner.pop("scale")
        big = 3.0 * max(w, h)
        if kind == "circle":
            boxes = [[(where[0] - r) / w, (where[1] - r) / h, 2 * r / w, 2 * r / h] for r in (max(r, 1.0) for r in reach)] + [[(where[0] - big) / w, (where[1] - big) / h, 2 * big / w, 2 * big / h]]
            shape = {"kind": "paint", "shape": "ellipse"}
        else:  # a very large square whose leading side is the border
            c, s = where
            along = -s * w / 2 + c * h / 2
            at = [(c * (r - big / 2) - s * along, s * (r - big / 2) + c * along) for r in (*reach, big)]
            boxes = [[(x - big / 2) / w, (y - big / 2) / h, big / w, big / h] for x, y in at]
            shape = {"kind": "paint", "shape": "rect", "rotate": round(math.degrees(math.atan2(s, c)), 2)}
        shape["box"] = {"keys": [[i, [round(v, 4) for v in x]] for i, x in enumerate(boxes)]}
        q["mask"] = {"node": shape}
        draft.notes.append({"what": "wipe", "frames": [int(start + a), int(start + b)], "shape": kind})


def soften(draft, layers, mixes, start):
    """Where one picture turns gradually into the next, let the two overlap."""
    for a, b, mix, *bright in mixes:
        t = (a + b + 1) // 2
        for q in [l for l in layers if l.get("span", [0])[0] == t and l["kind"] in ("media", "group")]:
            p = next((l for l in layers if l.get("span", [0, 0])[1] == t and l.get("box") == q.get("box") and l["kind"] in ("media", "group", "paint")), None)
            if p is None or q.get("mask"):
                continue
            shift = t - a
            q["span"] = [a, q["span"][1]]
            for f in q.get("filters", ()):
                if "span" in f:
                    f["span"] = [f["span"][0] + shift, f["span"][1] + shift]
            p["span"] = [p["span"][0], b]
            slot = draft.slots.get(q.get("slot") or (q.get("children") or [{}])[0].get("slot"))
            if slot:
                slot["start"] -= shift
                slot["frames"] += shift
            keys = simplify([[0, [0.0]]] + [[i + 1, [m]] for i, m in enumerate(mix)] + [[b - a, [1.0]]], .05)
            if bright and (abs(bright[0] - 1) > .12 or abs(bright[1]) > .06):
                g, up = (round(v, 3) for v in bright)
                light = [g, 0, 0, up, 0, g, 0, up, 0, 0, g, up]
                q.setdefault("filters", []).append({"type": "matrix", "m": light, "span": [1, b - a]})
                p.setdefault("filters", []).append({"type": "matrix", "m": light, "span": [a + 1 - p["span"][0], b - p["span"][0]]})
            q["opacity"] = {"keys": [[k, min(max(v[0], 0), 1)] for k, v in keys]}
            draft.notes.append({"what": "blend", "frames": [start + a, start + b]})


def returns(draft):
    """Footage that comes back later in the reel."""
    names = sorted(draft.looks, key=lambda s: draft.slots[s]["start"])
    for i, b in enumerate(names):
        for a in names[:i]:
            if "same_as" in draft.slots[a] or abs(draft.slots[a]["shape"] - draft.slots[b]["shape"]) > .1:
                continue
            x, y = draft.looks[a], draft.looks[b]
            if x.std() > 12 and like(x, cv2.resize(y, x.shape[1::-1])) > .86 and draft.slots[b]["start"] - draft.slots[a]["start"] - draft.slots[a]["frames"] >= 0:
                draft.slots[b]["same_as"] = a
                break


def read(path):
    """Measure a reel. Returns (draft plan without output settings, evidence, frames read at 480)."""
    reel = Reel(path)
    draft = Draft(reel)
    cli.log("  looking for windows, layers and moves...")
    P = reel.part()
    n, h, w = P.shape[:3]
    (x0, y0, x1, y1), colour = layout.bars(P)
    canvas = [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]
    # Find the edge of the active picture on a full-size frame; a pixel row matters there.
    whole = canvas == [0, 0, 1, 1]
    if not whole:
        canvas = exact_canvas(reel, canvas, n)
    del P
    layers, owner, V = read_part(draft, canvas, 0, None if whole else n)
    scene_ = layers if whole else [{"kind": "group", "id": "picture", "box": [round(v, 6) for v in canvas], "children": layers}]
    if not whole and max(colour) > 8:
        scene_.insert(0, {"kind": "paint", "fill": hexed(colour)})
    for s in list(draft.slots.values()):
        if str(s.get("person", "")) == "":
            s.pop("person", None)
    fix_guesses(draft, scene_)
    returns(draft)

    def pictures(t):
        full = np.zeros((90, 160), np.int32)
        a, b = int(canvas[1] * 90), max(1, round((canvas[1] + canvas[3]) * 90))
        c, d = int(canvas[0] * 160), max(1, round((canvas[0] + canvas[2]) * 160))
        full[a:b, c:d] = cv2.resize(owner[min(t, len(owner) - 1)].astype(np.float32), (d - c, b - a), interpolation=cv2.INTER_NEAREST)
        return full
    found = marks(reel, pictures, n, canvas) if len(draft.slots) >= 4 else []
    return {"frames": n, "scene": scene_, "parts": draft.parts, "slots": draft.slots, "words": {}, "graphs": {}}, {"canvas": canvas, "marks": found, "notes": draft.notes, "masks": getattr(draft, "masks", {}), "windows": draft.windows, "views": draft.views}, V


def exact_canvas(reel, canvas, n):
    rows, cols = [], []
    for t in np.linspace(0, max(0, n - 2), 7).astype(int):
        f = next(iter(media.read_frames(reel.info, media.even(reel.w), media.even(reel.h), reel.info["fps"], start=t / reel.fps, count=1))).astype(np.float32)
        c = np.median(np.concatenate([f[0], f[-1]]) if canvas[3] < 1 else np.concatenate([f[:, 0], f[:, -1]]), 0)
        off = np.abs(f - c).max(2)
        rows.append(np.percentile(off, 80, 1))
        cols.append(np.percentile(off, 80, 0))
    out = []
    for v, a, b in ((np.max(cols, 0), canvas[0], canvas[0] + canvas[2]), (np.max(rows, 0), canvas[1], canvas[1] + canvas[3])):
        size = len(v)
        on = np.flatnonzero(v > 14)
        lo = 0 if a == 0 else int(on[0]) if len(on) else round(a * size)
        hi = size if b >= .9999 else int(on[-1]) + 1 if len(on) else round(b * size)
        out.append((lo / size, (hi - lo) / size))
    return [out[0][0], out[1][0], out[0][1], out[1][1]]


def fix_guesses(draft, nodes):
    """A shape that was guessed to announce the next shot needs that shot to exist."""
    for n in nodes:
        m = n.get("mask") or {}
        if str(m.get("person", "")).endswith("?"):
            name = m["person"][:-1]
            m["person"] = name if name in draft.slots else f"s{int(name[1:]) - 1}"
            draft.slots.pop(name + "?", None)
            draft.slots[m["person"]]["person"] = True
            m["at"] = 0
        fix_guesses(draft, n.get("children", ()))
