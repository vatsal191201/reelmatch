"""The recipe: an edit written as layers over time. This file checks a recipe and answers "what is where on frame n"; compose.py draws it.

A recipe ("schema": 3) holds
  frames   length of the edit
  scene    layers, drawn back to front
  parts    named layer lists that can be used more than once ("use")
  slots    what each piece of footage must be, and later which clip fills it
  words    the texts, by id
  graphs   small effects written for one project only (see graph.py)

A layer has a kind (media, paint, text, group, use), a span [first frame, end frame) on its parent's clock, and any of the properties in COMMON.
Positions are fractions of the parent. Lengths (stroke, blur, border, text size) are fractions of the parent's height.
Any number may be a constant or move over time: {"keys": [[frame, value], [frame, value, ease]], "ease": "linear"}. Frames count from the layer's own start.
An ease belongs to the stretch that ends at its key: hold, linear, in, out, in_out or [x1, y1, x2, y2].
"""
import bisect
import functools
import math

import numpy as np

from .cli import ToolError

KINDS = {"media", "paint", "text", "group", "use"}
BLENDS = {"normal", "screen", "multiply", "add", "difference", "overlay", "lighten", "darken"}
SHAPES = {"rect", "ellipse", "path", "line", "cross", "ring"}
COMMON = {"id", "kind", "span", "box", "rotate", "scale", "anchor", "shift", "corners", "radius", "shake", "opacity", "blend", "mask", "filters", "border", "shadow", "note"}
OWN = {"media": {"slot", "time", "fit", "focus"}, "paint": {"fill", "shape", "points", "stroke"},
       "text": {"words", "font", "size", "color", "align", "tracking", "stretch", "leading", "case"}, "group": {"children", "clip", "time"}, "use": {"part", "clip", "time"}}
FILTERS = {"matrix": {"m"}, "curve": {"points"}, "exposure": {"by"}, "contrast": {"by", "pivot"}, "saturate": {"by"}, "hue": {"by"}, "tint": {"color", "by"}, "invert": {"by"},
           "gray": {"by"}, "threshold": {"at"}, "posterize": {"levels"}, "blur": {"by"}, "motion_blur": {"by", "angle"}, "zoom_blur": {"by"}, "glow": {"by", "amount", "color"},
           "outline": {"by", "color"}, "rgb_split": {"by", "angle"}, "grain": {"by", "size"}, "halation": {"by", "size"}, "vignette": {"by"}, "pixelate": {"by"},
           "wave": {"by", "length", "speed"}, "graph": {"name", "values"}}
MOST_LAYERS, DEEPEST, LONGEST = 6000, 64, 60 * 60 * 5


def bad(message):
    raise ToolError(f"The recipe is broken: {message}", "Fix edit_plan.json or go back a version.")


# ---------- numbers that move ----------

@functools.lru_cache(4096)
def bezier(x1, y1, x2, y2, u):
    lo, hi = 0.0, 1.0
    for _ in range(24):
        m = (lo + hi) / 2
        x = 3 * (1 - m) ** 2 * m * x1 + 3 * (1 - m) * m * m * x2 + m ** 3
        lo, hi = (m, hi) if x < u else (lo, m)
    m = (lo + hi) / 2
    return 3 * (1 - m) ** 2 * m * y1 + 3 * (1 - m) * m * m * y2 + m ** 3


EASES = {"linear": lambda u: u, "in": lambda u: u ** 3, "out": lambda u: 1 - (1 - u) ** 3, "in_out": lambda u: 4 * u ** 3 if u < .5 else 1 - (2 - 2 * u) ** 3 / 2}


def ease(kind, u):
    return bezier(*kind, u) if isinstance(kind, (list, tuple)) else EASES[kind](u)


def moving(v):
    return isinstance(v, dict) and "keys" in v


def at(v, u, default=None):
    """Value of a property on local frame u."""
    if v is None:
        return default
    if not moving(v):
        return v
    keys = v["keys"]
    if u <= keys[0][0]:
        return keys[0][1]
    if u >= keys[-1][0]:
        return keys[-1][1]
    i = bisect.bisect_right(keys, u, key=lambda k: k[0])
    a, b = keys[i - 1], keys[i]
    how = b[2] if len(b) > 2 else v.get("ease", "linear")
    if how == "hold":
        return a[1]
    k = ease(tuple(how) if isinstance(how, list) else how, (u - a[0]) / (b[0] - a[0]))
    if isinstance(a[1], (list, tuple)):
        return [p + (q - p) * k for p, q in zip(a[1], b[1])]
    return a[1] + (b[1] - a[1]) * k


def keys_of(v):
    return v["keys"] if moving(v) else [[0, v]]


# ---------- checking ----------

def _number(v, what, size=None, low=None, high=None):
    for key in keys_of(v):
        if moving(v) and (len(key) not in (2, 3) or not isinstance(key[0], (int, float))):
            bad(f"{what} has a key that is not [frame, value]")
        x = key[1]
        xs = x if isinstance(x, (list, tuple)) else [x]
        if size and len(xs) != size and not (size == 2 and len(xs) == 1):
            bad(f"{what} needs {size} numbers")
        for n in xs:
            if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or abs(n) > 1e5:
                bad(f"{what} is not a sensible number")
            if low is not None and n < low or high is not None and n > high:
                bad(f"{what} must be between {low} and {high}")
        if moving(v) and len(key) == 3:
            _ease(key[2], what)
    if moving(v):
        times = [k[0] for k in v["keys"]]
        if not times or any(b <= a for a, b in zip(times, times[1:])):
            bad(f"the keys of {what} are not in order")
        _ease(v.get("ease", "linear"), what)
        if set(v) - {"keys", "ease"}:
            bad(f"{what} has unknown settings {sorted(set(v) - {'keys', 'ease'})}")


def _ease(e, what):
    if e != "hold" and e not in EASES.keys() if isinstance(e, str) else not (isinstance(e, (list, tuple)) and len(e) == 4 and all(isinstance(x, (int, float)) and abs(x) < 10 for x in e) and 0 <= e[0] <= 1 and 0 <= e[2] <= 1):
        bad(f"{what} has unknown easing {e!r}")


def _colour(c, what):
    from PIL import ImageColor
    try:
        ImageColor.getrgb(c)
    except (ValueError, AttributeError, TypeError):
        bad(f"{what} is not a colour: {c!r}")


def walk(plan):
    """Every layer in the recipe, masks included, with the name of the part it lives in."""
    def each(nodes, home):
        for n in nodes:
            yield n, home
            yield from each(n.get("children", ()), home)
            if isinstance(n.get("mask"), dict) and n["mask"].get("node"):
                yield from each([n["mask"]["node"]], home)
    yield from each(plan["scene"], None)
    for name, nodes in plan.get("parts", {}).items():
        yield from each(nodes, name)


def _check(n, plan, inside, seen, count, depth):
    count[0] += 1
    name = n.get("id", n.get("kind"))
    if depth > DEEPEST:
        bad("layers are nested too deeply")
    kind = n.get("kind")
    if kind not in KINDS:
        bad(f"layer {name!r} has unknown kind {kind!r}")
    if extra := set(n) - COMMON - OWN[kind]:
        bad(f"layer {name!r} has unknown settings {sorted(extra)}")
    if "span" in n:
        a, b = n["span"] if len(n["span"]) == 2 else bad(f"layer {name!r} needs a span [start, end]")
        if not (isinstance(a, int) and isinstance(b, int) and a < b and abs(a) < LONGEST and b <= LONGEST):
            bad(f"layer {name!r} has an impossible span {n['span']}")
    for key, size, lo, hi in (("box", 4, -100, 100), ("rotate", None, None, None), ("scale", 2, -100, 100), ("anchor", 2, -100, 100), ("shift", 2, -100, 100),
                              ("corners", 8, -100, 100), ("radius", None, 0, 1), ("opacity", None, 0, 1), ("time", None, None, None), ("size", None, 0, 20),
                              ("tracking", None, -2, 5), ("stretch", None, .05, 20), ("leading", None, .1, 10), ("stroke", None, 0, 2), ("focus", 2, 0, 1)):
        if key in n:
            _number(n[key], f"{key} of {name!r}", size, lo, hi)
    if n.get("blend", "normal") not in BLENDS:
        bad(f"layer {name!r} has unknown blend {n['blend']!r}")
    if n.get("shake"):
        if set(n["shake"]) - {"x", "y", "rotate", "scale", "every", "seed"}:
            bad(f"shake of {name!r} has unknown settings")
        for k, v in n["shake"].items():
            _number(v, f"shake {k} of {name!r}", low=0)
    for f in n.get("filters", ()):
        if f.get("type") not in FILTERS:
            bad(f"layer {name!r} has unknown filter {f.get('type')!r}")
        if extra := set(f) - FILTERS[f["type"]] - {"type", "span"}:
            bad(f"filter {f['type']} of {name!r} has unknown settings {sorted(extra)}")
        for k, v in f.items():
            if k == "color":
                _colour(v, f"{f['type']} colour of {name!r}")
            elif k == "points":
                for p in v:
                    _number(p, f"curve of {name!r}", 2)
            elif k == "m":
                _number(v, f"matrix of {name!r}", 12, -50, 50)
            elif k == "values":
                for q in v.values():
                    _number(q, f"effect value of {name!r}")
            elif k == "by" and f["type"] in ("blur", "motion_blur", "zoom_blur", "glow", "outline", "rgb_split", "wave"):
                _number(v, f"{f['type']} of {name!r}", low=0, high=2)
            elif k not in ("type", "span", "name"):
                _number(v, f"{k} of {name!r}")
        if f["type"] == "graph" and f.get("name") not in plan.get("graphs", {}):
            bad(f"layer {name!r} uses an effect that is not in this recipe")
    for key in ("border", "shadow"):
        if key in n:
            if set(n[key]) - {"width", "color", "blur", "shift", "opacity"}:
                bad(f"{key} of {name!r} has unknown settings")
            _colour(n[key].get("color", "#fff"), f"{key} of {name!r}")
            for k in ("width", "blur", "opacity"):
                if k in n[key]:
                    _number(n[key][k], f"{key} {k} of {name!r}", low=0, high=2)
    m = n.get("mask")
    if m is not None:
        if set(m) - {"node", "person", "at", "invert", "feather", "grow", "use"} or not ("node" in m) ^ ("person" in m):
            bad(f"the mask of {name!r} must hold either a layer or a person")
        if "person" in m and m["person"] not in plan["slots"]:
            bad(f"the mask of {name!r} asks for footage {m['person']!r}, which does not exist")
        if "node" in m:
            _check(m["node"], plan, inside, seen, count, depth + 1)
    if kind == "media" and n.get("slot") not in plan["slots"]:
        bad(f"layer {name!r} asks for footage {n.get('slot')!r}, which does not exist")
    if kind == "media" and n.get("fit", "cover") not in ("cover", "contain", "stretch"):
        bad(f"layer {name!r} has unknown fit {n['fit']!r}")
    if kind == "text" and n.get("words") not in plan["words"]:
        bad(f"layer {name!r} asks for words {n.get('words')!r}, which do not exist")
    if kind == "paint":
        if n.get("shape", "rect") not in SHAPES:
            bad(f"layer {name!r} has unknown shape {n['shape']!r}")
        fill = n.get("fill", "#ffffff")
        if isinstance(fill, dict):
            if fill.get("type") not in ("linear", "radial") or len(fill.get("stops", ())) < 2:
                bad(f"the gradient of {name!r} needs a type and at least two stops")
            for s in fill["stops"]:
                _colour(s[1], f"gradient of {name!r}")
        else:
            _colour(fill, f"fill of {name!r}")
        for p in n.get("points", ()):
            if moving(p):
                bad(f"single points of {name!r} cannot move; give the layer a moving box instead")
        if n.get("shape") in ("path", "line") and len(n.get("points", ())) < (2 if n["shape"] == "line" else 3):
            bad(f"shape {name!r} needs points")
    if kind == "use":
        part = n.get("part")
        if part not in plan.get("parts", {}):
            bad(f"layer {name!r} uses part {part!r}, which does not exist")
        if part in inside:
            bad(f"part {part!r} contains itself")
        seen.setdefault(part, -1)
        if seen[part] < depth:  # deeper than before: check again for depth
            seen[part] = depth
            for c in plan["parts"][part]:
                _check(c, plan, inside | {part}, seen, count, depth + 1)
    if count[0] > MOST_LAYERS * 4:
        bad("it has too many layers")
    for c in n.get("children", ()):
        _check(c, plan, inside, seen, count, depth + 1)


def validate(plan):
    for key in ("output", "scene", "slots", "words", "frames"):
        if key not in plan:
            bad(f"no {key!r}")
    out = plan["output"]
    if out["width"] % 2 or out["height"] % 2:
        bad("output size must be even")
    if not (isinstance(plan["frames"], int) and 0 < plan["frames"] <= LONGEST):
        bad("its length makes no sense")
    if out.get("audio", "none") not in ("none", "clips", "track"):
        bad("output.audio must be 'none', 'clips' or 'track'")
    from . import graph
    for name, g in plan.get("graphs", {}).items():
        graph.validate(g, name)
    count, seen = [0], {}
    for n in plan["scene"]:
        _check(n, plan, frozenset(), seen, count, 0)
    for name, nodes in plan.get("parts", {}).items():
        if name not in seen:
            for n in nodes:
                _check(n, plan, frozenset({name}), seen, count, 1)
    if sum(1 for _ in walk(plan)) > MOST_LAYERS:
        bad("it has too many layers")


# ---------- where a layer is ----------

def _shake(s, u):
    """Repeatable jitter: a new random offset every few frames, eased between them."""
    every = max(1, at(s.get("every"), u, 1))
    k = u / every
    i = math.floor(k)
    pick = lambda j: np.random.default_rng([int(at(s.get("seed"), u, 1)), 7919, j + 100000]).uniform(-1, 1, 4)
    f = k - i
    v = pick(i) * (1 - f) + pick(i + 1) * f if every > 1 else pick(i)
    return [float(v[j]) * at(s.get(key), u, 0) for j, key in enumerate(("x", "y", "rotate", "scale"))]


def place(n, u, parent):
    """(matrix from the layer's own pixels to its parent's pixels, layer size). `parent` is the parent's size; matrices are 3x3."""
    W, H = parent
    x, y, w, h = at(n.get("box"), u, (0, 0, 1, 1))
    w, h = w * W, h * H
    flip = np.diag([math.copysign(1, w) if w else 1, math.copysign(1, h) if h else 1, 1.0])
    x, y = x * W, y * H
    size = abs(w), abs(h)
    sx, sy = at(n.get("shift"), u, (0, 0))
    turn = at(n.get("rotate"), u, 0)
    grow = at(n.get("scale"), u, 1)
    gx, gy = grow if isinstance(grow, (list, tuple)) else (grow, grow)
    if n.get("shake"):
        jx, jy, jr, js = _shake(n["shake"], u)
        sx, sy, turn, gx, gy = sx + jx, sy + jy, turn + jr, gx * (1 + js), gy * (1 + js)
    M = np.array([[1.0, 0, x + sx * W], [0, 1.0, y + sy * H], [0, 0, 1]]) @ flip
    if turn or gx != 1 or gy != 1:
        ax, ay = at(n.get("anchor"), u, (.5, .5))
        ax, ay = ax * size[0], ay * size[1]
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        R = np.array([[c * gx, -s * gy, 0], [s * gx, c * gy, 0], [0, 0, 1.0]])
        M = M @ np.array([[1, 0, ax], [0, 1, ay], [0, 0, 1.0]]) @ R @ np.array([[1, 0, -ax], [0, 1, -ay], [0, 0, 1.0]])
    if n.get("corners") is not None and min(size) > 0:
        import cv2
        c = np.float32(at(n["corners"], u)).reshape(4, 2) * np.float32(size)
        base = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
        M = M @ cv2.getPerspectiveTransform(base, c)
    return M, size


def alive(n, t):
    """The layer's own frame number on its parent's frame t, or None when it is not showing."""
    a, b = n.get("span", (None, None))
    if a is None:
        return t
    return t - a if a <= t < b else None


def inner_time(n, u):
    return at(n["time"], u) if "time" in n else u


def visit(plan, t, size, fn):
    """Call fn(layer, own frame, matrix to screen, layer size) for every media layer showing on frame t, back to front."""
    def go(nodes, t, M, box):
        for n in nodes:
            u = alive(n, t)
            if u is None or at(n.get("opacity"), u, 1) <= 0:
                continue
            m, own = place(n, u, box)
            m = M @ m
            m_ = n.get("mask") or {}
            if "node" in m_:
                go([m_["node"]], u, m, own)
            if n["kind"] == "media" or "person" in m_:
                fn(n, u, m, own)
            if n["kind"] in ("group", "use"):
                go(n["children"] if n["kind"] == "group" else plan["parts"][n["part"]], inner_time(n, u), m, own)
    go(plan["scene"], t, np.eye(3), size)
