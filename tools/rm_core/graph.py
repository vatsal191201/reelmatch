"""A small effect written for one project, for when no general part fits.

It is a list of steps, each a dict {"id": name, "op": operation, inputs...}. It is data, never code: there is no way to reach files, the network or Python from it.
Inputs name earlier steps, the built-in fields below, or are plain numbers. The last step is the result: a picture, or one channel used as the new coverage.

Built-in fields: picture (0..1 colour), alpha, x, y (0..1 across the layer), t (own frame number), aspect, and v.NAME for values set where the effect is used.
"""
import math

import cv2
import numpy as np

from .cli import ToolError

ONE = {"sin": np.sin, "cos": np.cos, "abs": np.abs, "floor": np.floor, "fract": lambda a: a - np.floor(a), "sqrt": lambda a: np.sqrt(np.maximum(a, 0)),
       "exp": lambda a: np.exp(np.clip(a, -50, 50)), "not": lambda a: 1 - a, "sign": np.sign}
TWO = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": lambda a, b: a / np.where(np.abs(b) < 1e-6, 1e-6, b), "min": np.minimum, "max": np.maximum,
       "pow": lambda a, b: np.power(np.maximum(a, 0), np.clip(b, -20, 20)), "atan2": np.arctan2, "less": lambda a, b: (a < b).astype(np.float32),
       "mod": lambda a, b: np.mod(a, np.where(np.abs(b) < 1e-6, 1e-6, b)), "length": np.hypot}
OPS = {**{k: ("a",) for k in ONE}, **{k: ("a", "b") for k in TWO}, "mix": ("a", "b", "by"), "smooth": ("a", "low", "high"), "sample": ("a", "x", "y"), "blur": ("a", "by"),
       "grow": ("a", "by"), "shrink": ("a", "by"), "noise": ("size", "seed"), "luma": ("a",), "channel": ("a", "index"), "join": ("r", "g", "b"), "edge": ("a",), "const": ("a",)}
FIELDS = {"picture", "alpha", "x", "y", "t", "aspect"}
MOST = 64


def bad(message):
    raise ToolError(f"The project's own effect is broken: {message}", "Fix it in edit_plan.json, or remove it.")


def validate(g, name):
    steps = g.get("steps") if isinstance(g, dict) else None
    if not steps or len(steps) > MOST or set(g) - {"steps", "note"}:
        bad(f"{name!r} needs between 1 and {MOST} steps")
    known = set(FIELDS)
    for s in steps:
        op = s.get("op")
        if op not in OPS:
            bad(f"unknown operation {op!r}")
        if set(s) - {"id", "op"} - set(OPS[op]):
            bad(f"step {s.get('id')!r} has unknown inputs")
        for k in OPS[op]:
            v = s.get(k)
            if isinstance(v, str):
                if v not in known and not (v.startswith("v.") and v[2:].isidentifier()):
                    bad(f"step {s.get('id')!r} uses {v!r}, which comes later or does not exist")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e5:
                bad(f"step {s.get('id')!r} needs {k!r}")
        if not isinstance(s.get("id"), str) or not s["id"].isidentifier() or s["id"] in known:
            bad(f"step name {s.get('id')!r} is missing, repeated or reserved")
        known.add(s["id"])


def _one(v):
    return v.mean(2) if isinstance(v, np.ndarray) and v.ndim == 3 else v


def _match(*vs):
    """Let single channels and pictures meet."""
    if any(isinstance(v, np.ndarray) and v.ndim == 3 for v in vs):
        return [v[..., None] if isinstance(v, np.ndarray) and v.ndim == 2 else v for v in vs]
    return vs


def run(g, picture, alpha, t, values, unit, origin=(0, 0), whole=None):
    """picture: float BGR 0..1 (not premultiplied), alpha 0..1. `whole` is the layer's size in pixels and `origin` where this patch sits in it. Returns (picture, alpha)."""
    h, w = alpha.shape
    W, H = whole or (w, h)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    env = {"picture": picture, "alpha": alpha, "x": (xs + .5 - origin[0]) / W, "y": (ys + .5 - origin[1]) / H, "t": float(t), "aspect": W / H}
    def get(v):
        if isinstance(v, str):
            if v in env:
                return env[v]
            if v[2:] not in values:
                bad(f"value {v[2:]!r} was not given")
            return float(values[v[2:]])
        return float(v)
    out = None
    with np.errstate(all="ignore"):
        for s in g["steps"]:
            op = s["op"]
            a = [get(s[k]) for k in OPS[op]]
            if op in ONE:
                out = ONE[op](np.asarray(a[0], np.float32))
            elif op in TWO:
                out = TWO[op](*_match(*a))
            elif op == "const":
                out = a[0]
            elif op == "mix":
                p, q, k = _match(*a)
                out = p + (q - p) * k
            elif op == "smooth":
                p, lo, hi = _match(*a)
                k = np.clip((p - lo) / np.where(np.abs(np.subtract(hi, lo)) < 1e-6, 1e-6, np.subtract(hi, lo)), 0, 1)
                out = k * k * (3 - 2 * k)
            elif op == "sample":
                mx = np.broadcast_to(np.float32(_one(a[1])), (h, w)) * W - .5 + origin[0]
                my = np.broadcast_to(np.float32(_one(a[2])), (h, w)) * H - .5 + origin[1]
                src = np.ascontiguousarray(np.broadcast_to(np.float32(a[0]), (h, w)) if np.ndim(a[0]) < 2 else a[0]).astype(np.float32)
                out = cv2.remap(src, np.nan_to_num(np.ascontiguousarray(mx)).astype(np.float32), np.nan_to_num(np.ascontiguousarray(my)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            elif op in ("blur", "grow", "shrink"):
                src = np.ascontiguousarray(np.broadcast_to(np.float32(a[0]), (h, w)) if np.ndim(a[0]) < 2 else a[0]).astype(np.float32)
                r = min(max(float(np.mean(a[1])), 0), .25) * unit
                if op == "blur":
                    out = cv2.GaussianBlur(src, (0, 0), r) if r > .3 else src
                else:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(0, round(r)) + 1,) * 2)
                    out = (cv2.dilate if op == "grow" else cv2.erode)(src, k)
            elif op == "noise":
                cell = max(1.0, float(np.mean(a[0])) * unit)
                rng = np.random.default_rng([abs(int(np.mean(a[1]))), 31])
                small = rng.random((max(2, int(H / cell) + 3), max(2, int(W / cell) + 3)), np.float32)
                out = cv2.remap(small, ((xs - origin[0]) / cell + 1).astype(np.float32), ((ys - origin[1]) / cell + 1).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            elif op == "luma":
                out = a[0] @ np.float32([.0722, .7152, .2126]) if np.ndim(a[0]) == 3 else a[0]
            elif op == "channel":
                out = a[0][..., 2 - int(np.clip(np.mean(a[1]), 0, 2))] if np.ndim(a[0]) == 3 else a[0]
            elif op == "join":
                out = np.stack([np.broadcast_to(np.float32(_one(a[i])), (h, w)) for i in (2, 1, 0)], -1)
            elif op == "edge":
                src = np.float32(np.broadcast_to(_one(a[0]), (h, w)))
                out = np.hypot(cv2.Sobel(src, cv2.CV_32F, 1, 0), cv2.Sobel(src, cv2.CV_32F, 0, 1))
            env[s["id"]] = out if np.ndim(out) == 0 else np.nan_to_num(np.asarray(out, np.float32), nan=0, posinf=1e5, neginf=-1e5)
    out = env[g["steps"][-1]["id"]]
    if np.ndim(out) == 3:
        return np.clip(out, 0, 1), alpha
    return picture, np.clip(np.broadcast_to(np.float32(out), (h, w)), 0, 1) * alpha
