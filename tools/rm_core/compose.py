"""Draws a recipe (scene.py) one frame at a time.

Every picture is sampled once, straight from its source to its final place on screen, however deeply its layer is nested, so nothing turns soft.
Colours are premultiplied floats: 0..255 for blue, green, red and 0..1 for coverage.
"""
import collections
import functools
import math
import threading

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from . import graph, scene, text

INK = np.float32([.0722, .7152, .2126])


class Patch:
    """A rectangle of the screen being drawn on."""

    def __init__(self, x0, y0, x1, y1, data=None):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.data = np.zeros((y1 - y0, x1 - x0, 4), np.float32) if data is None else data

    def within(self, x0, y0, x1, y1):
        return max(self.x0, x0), max(self.y0, y0), min(self.x1, x1), min(self.y1, y1)

    def view(self, area):
        x0, y0, x1, y1 = area
        return self.data[y0 - self.y0:y1 - self.y0, x0 - self.x0:x1 - self.x0]


class Small:
    """Pictures already shrunk or lettering already drawn, kept up to a number of bytes."""

    def __init__(self, limit=250e6):
        self.limit, self.used, self.items, self.lock = limit, 0, collections.OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        v = make()
        with self.lock:
            if key not in self.items:
                self.items[key] = v
                self.used += _bytes(v)
                while self.used > self.limit and len(self.items) > 1:
                    self.used -= _bytes(self.items.popitem(last=False)[1])
        return v


def _bytes(v):
    return sum(_bytes(x) for x in v) if isinstance(v, tuple) else getattr(v, "nbytes", 64)


def corners(size):
    w, h = size
    return np.float64([[0, 0], [w, 0], [w, h], [0, h]])


def project(M, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M.T
    return p[:, :2] / np.where(np.abs(p[:, 2:]) < 1e-9, 1e-9, p[:, 2:])


def scale_of(M, size):
    """Screen pixels per layer pixel, on average over the layer."""
    w, h = max(size[0], 1e-6), max(size[1], 1e-6)
    q = project(M, corners((w, h)))
    area = abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))) / 2
    return math.sqrt(area / (w * h))


def bounds(poly, grow=0):
    lo, hi = poly.min(0) - grow, poly.max(0) + grow
    return tuple(int(v) for v in (*np.floor(np.clip(lo, -1e6, 1e6)), *np.ceil(np.clip(hi, -1e6, 1e6))))


def upright(poly):
    """(x0, y0, x1, y1) when the outline is a level rectangle."""
    if len(poly) != 4:
        return None
    lo, hi = poly.min(0), poly.max(0)
    return (*lo, *hi) if np.all(np.minimum(np.abs(poly - lo), np.abs(poly - hi)) < 1e-4) else None


def cover(poly, area):
    """How much of each pixel the outline covers. None means all of every pixel."""
    x0, y0, x1, y1 = area
    if level := upright(poly):
        a, b, c, d = level
        if a <= x0 + 1e-3 and b <= y0 + 1e-3 and c >= x1 - 1e-3 and d >= y1 - 1e-3:
            return None
        px, py = np.arange(x0, x1), np.arange(y0, y1)
        side = lambda p, lo, hi: np.clip(np.minimum(p + 1, hi) - np.maximum(p, lo), 0, 1).astype(np.float32)
        return side(py, b, d)[:, None] * side(px, a, c)[None]
    k = 4 if (x1 - x0) * (y1 - y0) < 6e5 else 2
    big = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
    pts = np.round(np.clip((poly - (x0, y0)) * k - .5, -3e4, 3e4) * 64).astype(np.int32)
    cv2.fillPoly(big, [pts.reshape(-1, 1, 2)], 255, cv2.LINE_8, 6)
    return cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def outline(shape, size, inset=0.0, radius=0.0, points=None):
    """The shape's outline in the layer's own pixels."""
    w, h = size
    if shape == "ellipse" or shape == "ring":
        a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        return np.c_[w / 2 + max(w / 2 - inset, 0) * np.cos(a), h / 2 + max(h / 2 - inset, 0) * np.sin(a)]
    if shape in ("path", "line"):
        return np.float64([scene.at(p, 0) for p in points]) * (w, h)
    r = min(max(radius * min(w, h) - inset, 0), min(w, h) / 2 - inset) if radius else 0
    if r <= .01:
        return np.float64([[inset, inset], [w - inset, inset], [w - inset, h - inset], [inset, h - inset]])
    a = np.linspace(0, np.pi / 2, 24)
    out = [np.c_[cx + r * np.cos(a + q), cy + r * np.sin(a + q)] for cx, cy, q in
           ((w - inset - r, h - inset - r, 0), (inset + r, h - inset - r, np.pi / 2), (inset + r, inset + r, np.pi), (w - inset - r, inset + r, 1.5 * np.pi))]
    return np.concatenate(out)


def bar(a, b, thick):
    d = np.subtract(b, a)
    n = np.float64([-d[1], d[0]]) / max(np.hypot(*d), 1e-9) * thick / 2
    return np.float64([a + n, b + n, b - n, a - n])


def rgba(colour):
    c = ImageColor.getrgb(colour)
    return np.float32([c[2], c[1], c[0]]), (c[3] / 255 if len(c) == 4 else 1.0)


def put(dst, colour, alpha, blend="normal"):
    """Lay premultiplied `colour` with coverage `alpha` (h, w, 1) onto dst in place."""
    if blend == "normal":
        dst *= 1 - alpha
        dst[..., :3] += colour
        dst[..., 3:] += alpha
        return
    under, seen = dst[..., :3], dst[..., 3:]
    a = np.maximum(alpha, 1e-4)
    top = colour / a
    base = under / np.maximum(seen, 1e-4)
    if blend == "screen":
        mix = 255 - (255 - top) * (255 - base) / 255
    elif blend == "multiply":
        mix = top * base / 255
    elif blend == "add":
        mix = np.minimum(top + base, 255)
    elif blend == "difference":
        mix = np.abs(top - base)
    elif blend == "lighten":
        mix = np.maximum(top, base)
    elif blend == "darken":
        mix = np.minimum(top, base)
    else:
        mix = np.where(base < 127.5, 2 * top * base / 255, 255 - 2 * (255 - top) * (255 - base) / 255)
    dst[..., :3] = under * (1 - alpha) + (mix * seen + top * (1 - seen)) * alpha
    dst[..., 3:] = seen + alpha * (1 - seen)


def _simple(n, u):
    return n.get("blend", "normal") == "normal" and not any(n.get(k) for k in ("mask", "filters", "border", "shadow")) and not scene.at(n.get("radius"), u, 0)


class Painter:
    """Draws frames of one plan. `sources` answers picture(slot, position) -> (BGR picture, coverage or None, name for caching) and person(slot, position)."""

    def __init__(self, plan, sources, seed=0):
        self.plan, self.sources, self.seed = plan, sources, seed
        self.size = plan["output"]["width"], plan["output"]["height"]
        self.small, self.now = Small(), 0

    still = True  # nothing from here up to the whole picture is moving

    def frame(self, t, background=(0, 0, 0)):
        self.now = t
        W, H = self.size
        p = Patch(0, 0, W, H)
        p.data[..., :3], p.data[..., 3] = background, 1
        self.layers(self.plan["scene"], t, np.eye(3), self.size, p, [])
        return np.clip(p.data[..., :3] + .5, 0, 255).astype(np.uint8)

    # ----- the tree -----

    def layers(self, nodes, t, M, box, target, clips):
        first = 0
        for i, n in enumerate(nodes):
            if self.hides_all(n, t, M, box, target, clips):
                first = i
        for n in nodes[first:]:
            u = scene.alive(n, t)
            if u is not None:
                was, self.still = self.still, self.still and not n.get("shake") and not any(scene.moving(n.get(k)) for k in ("box", "rotate", "scale", "shift", "corners"))
                self.layer(n, u, M, box, target, clips)
                self.still = was

    def hides_all(self, n, t, M, box, target, clips):
        """A plain picture or colour that covers everything already drawn here, so what is under it can be skipped."""
        u = scene.alive(n, t)
        if u is None or clips or n["kind"] not in ("media", "paint") or not _simple(n, u) or scene.at(n.get("opacity"), u, 1) < 1:
            return False
        if n["kind"] == "paint" and (n.get("shape", "rect") != "rect" or "stroke" in n or not isinstance(n.get("fill", "#fff"), str) or rgba(n.get("fill", "#fff"))[1] < 1):
            return False
        if n["kind"] == "media" and (n.get("fit") == "contain" or self.sources.see_through(n["slot"])):
            return False
        m, own = scene.place(n, u, box)
        level = upright(project(M @ m, corners(own)))
        return bool(level) and level[0] <= target.x0 and level[1] <= target.y0 and level[2] >= target.x1 and level[3] >= target.y1

    def layer(self, n, u, M, box, target, clips):
        strength = scene.at(n.get("opacity"), u, 1)
        if strength <= 0:
            return
        m, own = scene.place(n, u, box)
        m = M @ m
        if min(own) <= 0 or not np.isfinite(m).all():
            return
        unit = box[1] * scale_of(M, box)
        quad = project(m, corners(own))
        if self.still and upright(quad) and np.ptp(np.round(quad), 0).min() >= 1:
            quad = np.round(quad)  # neighbours that share a border between two pixels would leave a dark hairline there
        loose = n["kind"] in ("group", "use") and not n.get("clip", True)
        if _simple(n, u) and (strength >= 1 or n["kind"] not in ("group", "use")):
            self.content(n, u, m, own, box, unit, quad, loose, strength, target, clips)
            return
        # Everything else is drawn on its own sheet first.
        reach = self.reach(n, u, unit)
        spill = bounds(quad, reach + unit * .6 * (n["kind"] == "text"))
        area = (target.x0 - reach, target.y0 - reach, target.x1 + reach, target.y1 + reach)
        area = area if loose else (max(area[0], spill[0]), max(area[1], spill[1]), min(area[2], spill[2]), min(area[3], spill[3]))
        if area[2] <= area[0] or area[3] <= area[1]:
            return
        sheet = Patch(*area)
        self.content(n, u, m, own, box, unit, quad, loose, 1, sheet, [])
        if r := scene.at(n.get("radius"), u, 0):
            c = cover(project(m, outline("rect", own, radius=r)), area)
            if c is not None:
                sheet.data *= c[..., None]
        if n.get("mask"):
            sheet.data *= self.mask(n, u, m, own, unit, area)[..., None]
        for i, f in enumerate(n.get("filters", ())):
            a, b = f.get("span", (None, None))
            if a is None or a <= u < b:
                sheet.data = self.filter(f, u if a is None else u - a, sheet, unit, m, own, i)
        if b := n.get("border"):
            self.border(n, b, u, m, own, unit, sheet)
        view = target.within(*area)
        if view[2] <= view[0] or view[3] <= view[1]:
            return
        if s := n.get("shadow"):
            self.shadow(s, u, unit, sheet, view, target, clips, strength)
        part = sheet.view(view)
        a = strength * self.clip(clips, view)
        put(target.view(view), part[..., :3] * a, part[..., 3:] * a, n.get("blend", "normal"))

    def reach(self, n, u, unit):
        """How far outside a layer its blur, glow or shadow can be felt, in pixels."""
        r = 0.0
        for f in n.get("filters", ()):
            by = scene.at(f.get("by"), u, 0) if f["type"] in ("blur", "glow", "motion_blur", "outline", "rgb_split", "wave") else .012 if f["type"] == "halation" else .25 if f["type"] == "graph" else 0
            r += by * unit * (3 if f["type"] in ("blur", "glow", "halation") else 1)
        if s := n.get("shadow"):
            r += (3 * scene.at(s.get("blur"), u, 0) + max(abs(v) for v in s.get("shift", (0, 0)))) * unit
        return min(math.ceil(r) + 2, 1200)

    def clip(self, clips, area):
        out = 1.0
        for poly in clips:
            c = cover(poly, area)
            if c is not None:
                out = out * c[..., None]
        return out

    def content(self, n, u, m, own, box, unit, quad, loose, strength, target, clips):
        kind = n["kind"]
        if kind in ("group", "use"):
            if not loose:
                level = upright(quad)
                seen = target.within(*bounds(quad))
                if seen[2] <= seen[0] or seen[3] <= seen[1]:
                    return
                if not (level and level[0] <= target.x0 and level[1] <= target.y0 and level[2] >= target.x1 and level[3] >= target.y1):
                    clips = [*clips, quad]
                if seen != (target.x0, target.y0, target.x1, target.y1):
                    target = Patch(*seen, target.view(seen))
            self.layers(n["children"] if kind == "group" else self.plan["parts"][n["part"]], scene.inner_time(n, u), m, own, target, clips)
        elif kind == "media":
            self.media(n, u, m, own, quad, strength, target, clips)
        elif kind == "paint":
            self.paint(n, u, m, own, unit, strength, target, clips)
        else:
            self.words(n, u, m, own, box, strength, target, clips)

    # ----- what layers show -----

    def fit(self, n, u, iw, ih, own):
        """Matrix from a picture's pixels to the layer's own pixels."""
        w, h = own
        how = n.get("fit", "cover")
        if how == "stretch":
            return np.diag([w / iw, h / ih, 1.0])
        k = (max if how == "cover" else min)(w / iw, h / ih)
        fx, fy = scene.at(n.get("focus"), u) or self.sources.focus(n.get("slot"))
        if how == "contain":
            fx = fy = .5
        x = min(max(w / 2 - fx * iw * k, w - iw * k), 0) if how == "cover" else (w - iw * k) / 2
        y = min(max(h / 2 - fy * ih * k, h - ih * k), 0) if how == "cover" else (h - ih * k) / 2
        return np.array([[k, 0, x], [0, k, y], [0, 0, 1.0]])

    def sample(self, img, name, T, area):
        """`img` as seen through matrix T (its pixels to the screen) over a screen area."""
        x0, y0, x1, y1 = area
        ih, iw = img.shape[:2]
        k = scale_of(T, (iw, ih))
        if k < .97:  # average pixels when shrinking, so fine detail does not shimmer
            w, h = max(1, round(iw * k)), max(1, round(ih * k))
            key = (name, w, h)
            img = self.small.get(key, lambda: cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)) if name is not None else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            T = T @ np.diag([iw / w, ih / h, 1.0])
        # Pixel centres, not corners, are what the warp maps onto each other.
        T = np.array([[1, 0, -x0 - .5], [0, 1, -y0 - .5], [0, 0, 1.0]]) @ T @ np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1.0]])
        size = x1 - x0, y1 - y0
        if np.allclose(T, np.array([[1, 0, T[0, 2]], [0, 1, T[1, 2]], [0, 0, 1]]), atol=1e-6) and abs(T[0, 2] - round(T[0, 2])) < 1e-3 and abs(T[1, 2] - round(T[1, 2])) < 1e-3:
            dx, dy = -round(T[0, 2]), -round(T[1, 2])
            if dx >= 0 and dy >= 0 and dx + size[0] <= img.shape[1] and dy + size[1] <= img.shape[0]:
                return img[dy:dy + size[1], dx:dx + size[0]]
        how = cv2.INTER_CUBIC if k > 1.03 else cv2.INTER_LINEAR
        if abs(T[2, 0]) < 1e-12 and abs(T[2, 1]) < 1e-12:
            return cv2.warpAffine(img, T[:2] / T[2, 2], size, flags=how, borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpPerspective(img, T, size, flags=how, borderMode=cv2.BORDER_REPLICATE)

    def media(self, n, u, m, own, quad, strength, target, clips):
        img, alpha, name = self.sources.picture(n["slot"], scene.at(n.get("time"), u, u))
        ih, iw = img.shape[:2]
        F = self.fit(n, u, iw, ih, own)
        if n.get("fit") == "contain":
            quad = project(m @ F, corners((iw, ih)))
        area = target.within(*bounds(quad))
        if area[2] <= area[0] or area[3] <= area[1]:
            return
        T = m @ F
        got = self.sample(img, name, T, area)
        c = cover(quad, area)
        a = None if c is None else c[..., None]
        if alpha is not None:
            see = self.sample(alpha, None if name is None else (name, "a"), T, area).astype(np.float32)[..., None] / 255
            a = see if a is None else a * see
        if clips:
            more = self.clip(clips, area)
            a = more if a is None else a * more
        if strength < 1:
            a = strength if a is None else a * strength
        dst = target.view(area)
        if a is None or isinstance(a, float) and a >= 1:
            dst[..., :3], dst[..., 3] = got, 1
            return
        a = np.float32(a) if np.ndim(a) == 0 else a
        put(dst, got * a, a if np.ndim(a) else np.full((*dst.shape[:2], 1), a, np.float32))

    def paint(self, n, u, m, own, unit, strength, target, clips):
        shape, stroke, r = n.get("shape", "rect"), n.get("stroke"), 0
        inside, polys = None, []
        thick = scene.at(stroke, u, .004) * unit / max(scale_of(m, own), 1e-9)  # in the layer's own pixels
        if shape == "line":
            pts = outline("line", own, points=n["points"])
            polys = [bar(a, b, thick) for a, b in zip(pts, pts[1:])]
        elif shape == "cross":
            w, h = own
            polys = [bar((0, h / 2), (w, h / 2), thick), bar((w / 2, 0), (w / 2, h), thick)]
        else:
            polys = [outline(shape, own, 0, r, n.get("points"))]
            if shape == "ring" or stroke is not None:
                if shape == "path":
                    p = polys[0]
                    polys = [bar(a, b, thick) for a, b in zip(p, np.roll(p, -1, 0))]
                else:
                    inside = outline(shape, own, thick)
        polys = [project(m, p) for p in polys]
        if self.still and inside is None and stroke is None:
            polys = [np.round(p) if upright(p) and np.ptp(np.round(p), 0).min() >= 1 else p for p in polys]
        area = target.within(*bounds(np.concatenate(polys), 1))
        if area[2] <= area[0] or area[3] <= area[1]:
            return
        a = np.zeros((area[3] - area[1], area[2] - area[0]), np.float32)
        for p in polys:
            c = cover(p, area)
            a = np.ones_like(a) if c is None else np.maximum(a, c)
        if inside is not None and np.ptp(inside, 0).min() > 0:
            c = cover(project(m, inside), area)
            a = np.zeros_like(a) if c is None else a * (1 - c)
        a = a[..., None] * self.clip(clips, area) * strength
        fill = n.get("fill", "#ffffff")
        if isinstance(fill, str):
            colour, o = rgba(fill)
            a = a * o
        else:
            colour, o = self.gradient(fill, u, m, own, area)
            a = a * o
        put(target.view(area), colour * a, a.astype(np.float32))

    def gradient(self, g, u, m, own, area):
        x0, y0, x1, y1 = area
        ys, xs = np.mgrid[y0:y1, x0:x1] + .5
        back = np.linalg.inv(m)
        p = np.stack([xs, ys, np.ones_like(xs)], -1) @ back.T
        x, y = p[..., 0] / p[..., 2] / own[0], p[..., 1] / p[..., 2] / own[1]
        if g["type"] == "linear":
            a = math.radians(scene.at(g.get("angle"), u, 0))
            k = (x - .5) * math.cos(a) + (y - .5) * math.sin(a) + .5
        else:
            cx, cy = scene.at(g.get("center"), u, (.5, .5))
            k = np.hypot((x - cx) * own[0] / own[1], y - cy) / max(scene.at(g.get("radius"), u, .5), 1e-6)
        at, ink = zip(*((s[0], rgba(s[1])) for s in g["stops"]))
        colour = np.stack([np.interp(k, at, [c[0][i] for c in ink]) for i in range(3)], -1).astype(np.float32)
        return colour, np.interp(k, at, [c[1] for c in ink]).astype(np.float32)[..., None]

    def words(self, n, u, m, own, box, strength, target, clips):
        w = self.plan["words"][n["words"]]
        said = (w.get("text") or "").replace("\\n", "\n")
        if not said.strip():
            return
        said = {"upper": said.upper(), "lower": said.lower()}.get(n.get("case"), said)
        k = scale_of(m, own)
        size = scene.at(n.get("size"), u, .05) * box[1] * k
        if size < 1.5:
            return
        look = (said, n.get("font", "bold"), round(size * 4) / 4, round(scene.at(n.get("tracking"), u, 0), 4), round(scene.at(n.get("stretch"), u, 1), 4),
                scene.at(n.get("leading"), u, 1), n.get("align", "center"))
        ink = self.small.get(("words", *look), lambda: lettering(*look))
        ih, iw = ink.shape
        # In the layer's own pixels the block is centred on, or lined up with, the box.
        x = {"left": 0.0, "right": own[0] - iw / k}.get(n.get("align", "center"), (own[0] - iw / k) / 2)
        T = m @ np.array([[1 / k, 0, x], [0, 1 / k, (own[1] - ih / k) / 2], [0, 0, 1.0]])
        if abs(T[0, 1]) + abs(T[1, 0]) < 1e-9 and moving_nowhere(n):
            T[0, 2], T[1, 2] = round(T[0, 2]), round(T[1, 2])  # still lettering sits on whole pixels, and stays crisp
        area = target.within(*bounds(project(T, corners((iw, ih)))))
        if area[2] <= area[0] or area[3] <= area[1]:
            return
        a = self.sample(cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT), None, T @ np.array([[1, 0, -1], [0, 1, -1], [0, 0, 1.0]]), area).astype(np.float32)[..., None] / 255
        colour, o = rgba(n.get("color", "#ffffff"))
        a = a * self.clip(clips, area) * (strength * o)
        put(target.view(area), colour * a, a.astype(np.float32))

    # ----- masks, edges and shadows -----

    def mask(self, n, u, m, own, unit, area):
        k = n["mask"]
        x0, y0, x1, y1 = area
        if "node" in k:
            sheet = Patch(*area)
            v = scene.alive(k["node"], u)
            if v is not None:
                self.layer(k["node"], v, m, own, sheet, [])
            a = sheet.data[..., 3] if k.get("use", "alpha") == "alpha" else sheet.data[..., :3] @ INK / 255
        else:
            when = scene.at(k.get("at"), u, scene.at(n.get("time"), u, u) if n.get("slot") == k["person"] else u)
            shape, name = self.sources.person(k["person"], when)
            ih, iw = shape.shape
            F = self.fit({**n, "slot": k["person"]}, u, iw, ih, own)
            a = self.sample(shape, name, m @ F, area).astype(np.float32) / 255
            c = cover(project(m, corners(own)), area)
            a = a if c is None else a * c
        if g := scene.at(k.get("grow"), u, 0) * unit:
            r = max(1, round(abs(g)))
            a = (cv2.dilate if g > 0 else cv2.erode)(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        if f := scene.at(k.get("feather"), u, 0) * unit:
            a = cv2.GaussianBlur(a, (0, 0), max(f, .3))
        return 1 - a if k.get("invert") else a

    def border(self, n, b, u, m, own, unit, sheet):
        width = scene.at(b.get("width"), u, .01) * unit / max(scale_of(m, own), 1e-9)
        if width <= 0:
            return
        shape = n.get("shape", "rect") if n["kind"] == "paint" else "rect"
        r = scene.at(n.get("radius"), u, 0)
        node = (n.get("mask") or {}).get("node")
        if node and node["kind"] == "paint" and scene.alive(node, u) is not None:  # the edge belongs to the window, not to the box behind it
            v = scene.alive(node, u)
            mm, own = scene.place(node, v, own)
            m, shape, r = m @ mm, node.get("shape", "rect"), scene.at(node.get("radius"), v, 0)
            n = node
        area = sheet.x0, sheet.y0, sheet.x1, sheet.y1
        colour, o = rgba(b.get("color", "#ffffff"))
        if shape == "path":
            p = outline("path", own, points=n["points"])
            a = np.zeros(sheet.data.shape[:2], np.float32)
            for i, j in zip(p, np.roll(p, -1, 0)):
                c = cover(project(m, bar(i, j, width)), area)
                a = np.maximum(a, 1 if c is None else c)
        else:
            out, into = cover(project(m, outline(shape, own, 0, r)), area), cover(project(m, outline(shape, own, width, r)), area)
            a = (1 if out is None else out) * (1 - (1 if into is None else into)) * np.ones(sheet.data.shape[:2], np.float32)
        a = a[..., None] * (o * scene.at(b.get("opacity"), u, 1))
        put(sheet.data, colour * a, a)

    def shadow(self, s, u, unit, sheet, view, target, clips, strength):
        blur = scene.at(s.get("blur"), u, .01) * unit
        dx, dy = (v * unit for v in s.get("shift", (0, .01)))
        a = cv2.warpAffine(sheet.data[..., 3], np.float32([[1, 0, dx], [0, 1, dy]]), sheet.data.shape[1::-1])
        a = cv2.GaussianBlur(a, (0, 0), blur) if blur > .3 else a
        a = Patch(sheet.x0, sheet.y0, sheet.x1, sheet.y1, a[..., None]).view(view)
        colour, o = rgba(s.get("color", "#000000"))
        a = a * self.clip(clips, view) * (o * scene.at(s.get("opacity"), u, .5) * strength)
        put(target.view(view), colour * a, a)

    # ----- filters -----

    def filter(self, f, u, sheet, unit, m, own, i):
        d, kind = sheet.data, f["type"]
        by = scene.at(f.get("by"), u)
        if kind in LIGHT:
            a = d[..., 3:]
            seen = np.maximum(a, 1e-4)
            out = LIGHT[kind](d[..., :3] / seen, f, u, 1 if by is None else by)
            d[..., :3] = np.clip(out, 0, 255) * a
            return d
        if kind == "blur":
            return cv2.GaussianBlur(d, (0, 0), by * unit) if by * unit > .3 else d
        if kind == "motion_blur":
            return streak(d, by * unit, scene.at(f.get("angle"), u, 0))
        if kind == "zoom_blur":
            cx, cy = project(m, [np.float64(own) / 2])[0] - (sheet.x0, sheet.y0)
            out, steps = np.zeros_like(d), 10
            for j in range(steps):
                z = 1 + by * j / (steps - 1)
                out += cv2.warpAffine(d, np.float32([[z, 0, cx - z * cx], [0, z, cy - z * cy]]), d.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
            return out / steps
        if kind == "glow":
            soft = cv2.GaussianBlur(d, (0, 0), max(by * unit, .3)) * scene.at(f.get("amount"), u, 1)
            if f.get("color"):
                soft[..., :3] = rgba(f["color"])[0] * np.minimum(soft[..., 3:], 1)
            soft[..., 3] = np.minimum(soft[..., 3], 1)
            soft[..., :3] = np.minimum(soft[..., :3], 255 * soft[..., 3:])
            return soft + d - soft * d / np.float32([255, 255, 255, 1])  # light adds up without burning out
        if kind == "outline":
            r = max(1, round(by * unit))
            wide = cv2.dilate(d[..., 3], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[..., None]
            colour, o = rgba(f.get("color", "#ffffff"))
            return d + np.concatenate([colour * wide * o, wide * o], -1) * (1 - d[..., 3:])
        if kind == "rgb_split":
            a = math.radians(scene.at(f.get("angle"), u, 0))
            dx, dy = by * unit * math.cos(a), by * unit * math.sin(a)
            slide = lambda c, k: cv2.warpAffine(d[..., c], np.float32([[1, 0, k * dx], [0, 1, k * dy]]), d.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
            return np.stack([slide(0, -1), d[..., 1], slide(2, 1), np.maximum(d[..., 3], np.maximum(slide(3, -1), slide(3, 1)))], -1)
        if kind == "grain":
            return self.grain(d, sheet, scene.at(f.get("by"), u, .03), scene.at(f.get("size"), u, .0012) * unit, i)
        if kind == "halation":
            hot = np.clip((d[..., :3].max(2) - 200) / 55, 0, 1)
            soft = cv2.GaussianBlur(hot, (0, 0), max(scene.at(f.get("size"), u, .012) * unit, .3))[..., None] * scene.at(f.get("by"), u, .1) * 255
            d[..., :3] = np.minimum(d[..., :3] + soft * np.float32([.12, .35, 1]) * d[..., 3:], 255 * d[..., 3:])
            return d
        if kind == "vignette":
            back = np.linalg.inv(m)
            ys, xs = np.mgrid[sheet.y0:sheet.y1, sheet.x0:sheet.x1] + .5
            p = np.stack([xs, ys, np.ones_like(xs)], -1) @ back.T
            r = np.hypot(p[..., 0] / p[..., 2] / own[0] - .5, p[..., 1] / p[..., 2] / own[1] - .5) / .7071
            d[..., :3] *= (1 - by * np.clip((r - .35) / .65, 0, 1) ** 2)[..., None].astype(np.float32)
            return d
        if kind == "pixelate":
            k = max(1, by * unit)
            h, w = d.shape[:2]
            return cv2.resize(cv2.resize(d, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        if kind == "wave":
            h, w = d.shape[:2]
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            long = max(scene.at(f.get("length"), u, .2) * unit, 1)
            return cv2.remap(d, xs + np.float32(by * unit) * np.sin(2 * np.pi * ((ys + sheet.y0) / long + u * scene.at(f.get("speed"), u, .05))).astype(np.float32), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # a project's own effect
        a = d[..., 3]
        x, y = project(m, [(0, 0)])[0]
        whole = own[0] * scale_of(m, own), own[1] * scale_of(m, own)
        values = {k: scene.at(v, u) for k, v in f.get("values", {}).items()}
        img, a = graph.run(self.plan["graphs"][f["name"]], d[..., :3] / np.maximum(a, 1e-4)[..., None] / 255, a, u, values, unit, (x - sheet.x0, y - sheet.y0), whole)
        return np.concatenate([img * 255 * a[..., None], a[..., None]], -1).astype(np.float32)

    def grain(self, d, sheet, by, size, i):
        """Film grain: strongest in the middle tones, new on every frame."""
        rng = np.random.default_rng([self.seed, self.now, i])
        h, w = d.shape[:2]
        k = max(size, .6)
        tile = rng.standard_normal((min(h, 720) + 8, min(w, 720) + 8), np.float32)
        tile = cv2.GaussianBlur(tile, (0, 0), k * .75)
        tile /= max(float(tile.std()), 1e-6)
        n = np.tile(tile, (h // tile.shape[0] + 1, w // tile.shape[1] + 1))[:h, :w]
        y = d[..., :3] @ INK / 255
        d[..., :3] = np.clip(d[..., :3] + (n * by * 255 * (.35 + 2.6 * y * (1 - y)))[..., None] * d[..., 3:], 0, 255 * d[..., 3:])
        return d


# ---------- filters that change colour only ----------

def _mix(new, old, by):
    return old + (new - old) * by


@functools.lru_cache(256)
def curve_table(points):
    """Smooth curve through (in, out) points, both 0..1, that never overshoots between them."""
    x, y = np.float64(points).T
    if len(x) < 3:
        return np.interp(np.linspace(0, 1, 1024), x, y).astype(np.float32) * 255
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    s = np.zeros(len(x))
    same = d[1:] * d[:-1] > 0
    s[1:-1][same] = (2 * d[1:] * d[:-1] / (d[1:] + d[:-1]))[same]
    s[0], s[-1] = d[0], d[-1]
    q = np.linspace(0, 1, 1024)
    i = np.clip(np.searchsorted(x, q, "right") - 1, 0, len(h) - 1)
    t = np.clip((q - x[i]) / h[i], 0, 1)
    out = y[i] * (1 + 2 * t) * (1 - t) ** 2 + s[i] * h[i] * t * (1 - t) ** 2 + y[i + 1] * t * t * (3 - 2 * t) + s[i + 1] * h[i] * t * t * (t - 1)
    return (np.clip(out, 0, 1) * 255).astype(np.float32)


def _curve(c, f, u, by):
    table = curve_table(tuple(tuple(scene.at(p, u)) for p in f["points"]))
    return table[np.clip(c * (1023 / 255), 0, 1023).astype(np.int32)]


def _matrix(c, f, u, by):
    m = np.float32(scene.at(f["m"], u)).reshape(3, 4)  # rows and columns in red, green, blue order; the last column is added
    return (c[..., ::-1] @ m[:, :3].T + m[:, 3] * 255)[..., ::-1]


def _hue(c, f, u, by):
    a = math.radians(by)
    cos, sin = math.cos(a), math.sin(a)
    k = np.float32([.213, .715, .072])
    m = np.outer(np.ones(3), k) + cos * (np.eye(3) - np.outer(np.ones(3), k)) + sin * np.float32([[-.213, -.715, .928], [.143, .140, -.283], [-.787, .715, .072]])
    return (c[..., ::-1] @ m.astype(np.float32).T)[..., ::-1]


LIGHT = {
    "matrix": _matrix, "curve": _curve, "hue": _hue,
    "exposure": lambda c, f, u, by: c * 2 ** by,
    "contrast": lambda c, f, u, by: (c - 255 * scene.at(f.get("pivot"), u, .5)) * by + 255 * scene.at(f.get("pivot"), u, .5),
    "saturate": lambda c, f, u, by: _mix(c, (c @ INK)[..., None], by),
    "gray": lambda c, f, u, by: _mix((c @ INK)[..., None], c, by),
    "invert": lambda c, f, u, by: _mix(255 - c, c, by),
    "tint": lambda c, f, u, by: _mix((c @ INK)[..., None] / 255 * rgba(f.get("color", "#ffffff"))[0], c, by),
    "threshold": lambda c, f, u, by: np.where((c @ INK)[..., None] >= 255 * scene.at(f.get("at"), u, .5), 255.0, 0.0).repeat(3, -1),
    "posterize": lambda c, f, u, by: np.round(c / 255 * (max(2, scene.at(f.get("levels"), u, 4)) - 1)) * 255 / (max(2, scene.at(f.get("levels"), u, 4)) - 1),
}


def streak(d, length, angle):
    n = max(1, round(length)) | 1
    if n < 3:
        return d
    k = np.zeros((n, n), np.float32)
    c, a = n // 2, math.radians(angle)
    cv2.line(k, (round(c - c * math.cos(a)), round(c - c * math.sin(a))), (round(c + c * math.cos(a)), round(c + c * math.sin(a))), 1.0)
    return cv2.filter2D(d, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)


# ---------- lettering ----------

def moving_nowhere(n):
    return not any(scene.moving(n.get(k)) for k in ("box", "shift", "scale", "rotate", "size", "corners")) and not n.get("shake")


def lettering(said, face, size, tracking, stretch, leading, align):
    """Coverage of a block of words. `tracking` is extra space per letter in letter heights, `stretch` widens the letters."""
    draw_at = max(4, size * max(1, stretch))  # draw at the larger size, then shrink one way
    font = text.load_font(face, draw_at)
    gap = tracking * draw_at / stretch
    lines = said.split("\n")
    wide = [font.getlength(l) if not tracking else sum(font.getlength(c) for c in l) + gap * max(len(l) - 1, 0) for l in lines]
    top, bottom = min(font.getbbox(l or "x")[1] for l in lines[:1]), max(font.getbbox(l or "x")[3] for l in lines[-1:])
    ink = font.getbbox("H")
    pitch = (ink[3] - ink[1]) * 1.32 * leading if len(lines) > 1 else 0
    pad = math.ceil(draw_at * .12)
    W, H = math.ceil(max(wide)) + 2 * pad, math.ceil(bottom - top + pitch * (len(lines) - 1)) + 2 * pad
    im = Image.new("L", (max(W, 1), max(H, 1)), 0)
    d = ImageDraw.Draw(im)
    for i, (l, w) in enumerate(zip(lines, wide)):
        x = pad + {"left": 0, "right": max(wide) - w}.get(align, (max(wide) - w) / 2)
        y = pad - top + i * pitch
        if not tracking:
            d.text((x, y), l, font=font, fill=255)
        else:
            for c in l:
                d.text((x, y), c, font=font, fill=255)
                x += font.getlength(c) + gap
    a = np.asarray(im)
    k = size / draw_at
    w, h = max(1, round(a.shape[1] * k * stretch)), max(1, round(a.shape[0] * k))
    return a if (h, w) == a.shape else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
