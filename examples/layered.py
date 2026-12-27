"""Synthetic edits made of layers, with known answers: tiles, cards, sliding splits, moving windows, freezes, ramps, flashes, soft changes.

Drawn here with plain OpenCV on purpose, not with the tool's own drawing code: a test that draws and reads with the same code proves little.
Truth: cuts [(frame, box)], windows [(frame, box)], treated [(start, end, box)], blends [(start, end)], still [(start, end)].
Boxes are shares of the picture: x, y, width, height.
"""
import cv2
import numpy as np
from synth import Scene

from rm_core import media

KINDS = [("hills", "day"), ("city", "dawn"), ("sea", "day"), ("market", "day"), ("hills", "dawn"), ("city", "day"), ("sea", "dawn"), ("market", "dawn"), ("city", "night")]
_scenes = {}


def shot(i, t, w, h, fast=1.0, zoom=(1.0, 1.0)):
    """Frame t of "camera clip" number i, at any size."""
    if i not in _scenes:
        _scenes[i] = Scene(*KINDS[i % len(KINDS)], 100 + i, (1500, 1500))
    way = 1 if i % 2 else -1
    return _scenes[i].frame(min(1, t * fast / 120), w, h, zoom=zoom, pan=(.5 * way, .1), t=t * fast / 30)


def paste(f, img, box):
    H, W = f.shape[:2]
    x, y, w, h = (int(round(v)) for v in (box[0] * W, box[1] * H, box[2] * W, box[3] * H))
    a, b, c, d = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if c > a and d > b:
        f[b:d, a:c] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[b - y:d - y, a - x:c - x]


def smooth(u):
    u = min(max(u, 0), 1)
    return u * u * (3 - 2 * u)


def tiles(W=640, H=360, n=72):
    """A 3 x 3 wall of pictures that change one at a time, one of them flashing negative."""
    cuts, treated, plan = [], [], {}
    rng = np.random.default_rng(3)
    k = 0
    for r in range(3):
        for c in range(3):
            at = sorted({0, *(int(v) for v in rng.integers(8, n - 8, 2))})
            at = [a for i, a in enumerate(at) if i == 0 or a - at[i - 1] >= 7]
            plan[r, c] = [(a, k + i) for i, a in enumerate(at)]
            cuts += [(a, (c / 3, r / 3, 1 / 3, 1 / 3)) for a in at if a]
            k += len(at)
    treated.append((40, 43, (1 / 3, 1 / 3, 1 / 3, 1 / 3)))
    out = []
    for t in range(n):
        f = np.zeros((H, W, 3), np.uint8)
        for (r, c), runs in plan.items():
            a, i = [q for q in runs if q[0] <= t][-1]
            im = shot(i, t - a + 10 * i % 50, W // 3 + 1, H // 3)
            x0, y0 = round(c * W / 3), round(r * H / 3)
            x1, y1 = round((c + 1) * W / 3), round((r + 1) * H / 3)
            im = cv2.resize(im, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            f[y0:y1, x0:x1] = 255 - im if (r, c) == (1, 1) and 40 <= t < 43 else im
        out.append(f)
    return out, {"cuts": cuts, "treated": treated, "windows": [(20, (c / 3, r / 3, 1 / 3, 1 / 3)) for r in range(3) for c in range(3)]}


def slide(W=360, H=640, n=70):
    """One picture, then a second pushes in from the right until both share the screen, then the line between them slides on."""
    out, windows = [], []
    for t in range(n):
        x = 1 - .5 * smooth((t - 18) / 12) - .2 * smooth((t - 46) / 10)
        f = shot(0, t, W, H)
        if x < 1:
            s = shot(3, t, W, H)
            e = int(round(x * W))
            f[:, e:] = s[:, :W - e]
            if t % 4 == 0 and x < .95:
                windows.append((t, (x, 0, 1 - x, 1)))
        out.append(f)
    return out, {"windows": windows, "cuts": []}


def keyhole(W=360, H=640, n=66):
    """A round window that travels over one clip and shows another, standing still behind it."""
    out, windows = [], []
    for t in range(n):
        f, s = shot(1, t, W, H), shot(2, t, W, H)
        u = smooth((t - 10) / 44)
        cx, cy, r = (.28 + .44 * u) * W, (.3 + .35 * u) * H, (.2 + .1 * np.sin(u * np.pi)) * W
        if 10 <= t < 56:
            m = np.zeros((H, W), np.uint8)
            cv2.circle(m, (int(cx * 16), int(cy * 16)), int(r * 16), 255, -1, cv2.LINE_AA, 4)
            a = m[..., None] / 255
            f = (s * a + f * (1 - a) + .5).astype(np.uint8)
            if t % 5 == 0:
                windows.append((t, ((cx - r) / W, (cy - r) / H, 2 * r / W, 2 * r / H)))
        out.append(f)
    return out, {"windows": windows, "cuts": []}


def ramp(W=360, H=640, n=75):
    """A clip that speeds up while the picture shakes, a hard cut, then a freeze with a shape lifted out in one colour."""
    rng = np.random.default_rng(5)
    out, at = [], 0.0
    for t in range(40):
        at += .3 + 3.2 * (t / 40) ** 2
        big = shot(4, at, int(W * 1.1), int(H * 1.1))
        dx, dy = rng.uniform(-1, 1, 2) * .03 * W if t >= 20 else (0, 0)
        out.append(cv2.warpAffine(big, np.float32([[1, 0, -.05 * W + dx], [0, 1, -.05 * H + dy]]), (W, H), flags=cv2.INTER_LINEAR))
    for t in range(40, n):
        f = shot(5, min(t, 52) if t < 66 else t - 14, W, H)
        if 55 <= t < 62:
            m = np.zeros((H, W), np.uint8)
            cv2.ellipse(m, (int(.45 * W), int(.45 * H)), (int(.1 * W), int(.07 * H)), 0, 0, 360, 255, -1, cv2.LINE_AA)
            cv2.rectangle(m, (int(.3 * W), int(.52 * H)), (int(.6 * W), int(.85 * H)), 255, -1)
            f = np.where(m[..., None] > 127, np.uint8([20, 110, 245]), f)
        out.append(f)
    return out, {"cuts": [(40, (0, 0, 1, 1))], "windows": [], "still": [(53, 66)], "treated": []}


def cards(W=360, H=640, n=84):
    """Each picture shrinks into the next one, which carries it along."""
    out, windows, cuts = [], [], []
    hold, move = 12, 12
    final = (.32, .36, .36, .36)

    def card(i, t):
        f = shot(i, 40, W, H)
        if i:
            paste(f, card(i - 1, t), final)
        return f
    for t in range(n):
        i, u = divmod(t, hold + move)
        f = card(i, t)
        if u >= hold and (i + 1) * (hold + move) < n + 1:
            k = 1 - (1 - final[2]) * smooth((u - hold + 1) / move)  # the new card is as much larger as the old one still is
            big = 1 / final[2] * k
            x, y = (-(p / final[2]) * (k - final[2]) / (1 - final[2]) for p in final[:2])
            nxt = card(i + 1, t)
            M = np.float32([[big, 0, x * W], [0, big, y * H]])
            f = cv2.warpAffine(nxt, M, (W, H), flags=cv2.INTER_LINEAR if big > 1 else cv2.INTER_AREA)
            if u % 4 == 0 or u == hold + move - 1:
                windows.append((t, (x + final[0] * big, y + final[1] * big, final[2] * big, final[3] * big)))
        out.append(f)
    return out, {"windows": windows, "cuts": cuts}


def soft(W=360, H=640, n=80):
    """Ordinary shots: a cut, a soft change, a white flash and a cut. Nothing here needs layers."""
    out = []
    for t in range(n):
        if t < 20:
            f = shot(6, t, W, H)
        elif t < 50:
            f = shot(3, t, W, H)
            if t >= 40:
                a = (t - 39) / 11
                f = cv2.addWeighted(f, 1 - a, shot(0, t, W, H), a, 0)
        else:
            f = shot(0, t, W, H) if t < 64 else shot(7, t, W, H)
        out.append(f)
    return out, {"cuts": [(20, (0, 0, 1, 1)), (64, (0, 0, 1, 1))], "blends": [(40, 50)], "windows": []}


EDITS = {"tiles": tiles, "slide": slide, "keyhole": keyhole, "ramp": ramp, "cards": cards, "soft": soft}


def write(path, name, fps=30, size=()):
    frames, truth = EDITS[name](*size)
    h, w = frames[0].shape[:2]
    with media.Writer(path, w, h, fps, crf=16) as sink:
        for f in frames:
            sink.write(f)
    return {**truth, "frames": len(frames), "size": (w, h)}


def score(plan, truth, W=320, H=320):
    """How much of the known answer a recipe holds: share of cuts at the right frame, of windows in the right place, of colour changes, soft changes and freezes."""
    from rm_core import rebuild, scene
    seen = {}

    def who(t):
        if t not in seen:
            seen[t] = rebuild.Trace({**plan, "output": {**plan["output"], "width": W, "height": H}}, (W, H), t)
        return seen[t]
    n, out = plan["frames"], {}

    def shown(t, box):
        """The layer that fills most of a box on a frame, by the footage it shows."""
        x, y, w, h = box
        tr = who(min(max(t, 0), n - 1))
        part = tr.who[int((y + .2 * h) * H):max(int((y + .2 * h) * H) + 1, int((y + .8 * h) * H)), int((x + .2 * w) * W):max(int((x + .2 * w) * W) + 1, int((x + .8 * w) * W))]
        v = int(np.bincount(np.maximum(part, 0).ravel()).argmax())
        return tr.layers[v - 1][0] if v else None
    if truth.get("cuts"):
        good = [any(shown(f + d - 1, b) != shown(f + d, b) for d in (-1, 0, 1)) for f, b in truth["cuts"]]
        out["cuts"] = float(np.mean(good))
    if truth.get("windows"):
        best = []
        for t, box in truth["windows"]:
            found = [0]
            size = 1000, 1000
            clip = lambda b: (max(b[0], 0), max(b[1], 0), min(b[0] + b[2], 1), min(b[1] + b[3], 1))

            def look(nodes, u, M, own):
                for q in nodes:
                    v = scene.alive(q, u)
                    if v is None:
                        continue
                    m, mine = scene.place(q, v, own)
                    m = M @ m
                    c = np.array([[0, 0, 1], [mine[0], 0, 1], [mine[0], mine[1], 1], [0, mine[1], 1]]) @ m.T
                    c = c[:, :2] / c[:, 2:] / 1000
                    a, b = clip(box), clip((*c.min(0), *(c.max(0) - c.min(0))))
                    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
                    found.append(i / max(area(a) + area(b) - i, 1e-9))
                    if (q.get("mask") or {}).get("node"):
                        look([q["mask"]["node"]], v, m, mine)
                    if q["kind"] in ("group", "use"):
                        look(q["children"] if q["kind"] == "group" else plan["parts"][q["part"]], scene.inner_time(q, v), m, mine)
            look(plan["scene"], t, np.eye(3), size)
            best.append(max(found))
        out["windows"], out["worst_window"] = float(np.mean(np.array(best) > .85)), float(min(best))
    spans = lambda want: [(at + (f.get("span") or (0, 0))[0], at + (f.get("span") or (0, b - at))[1]) for q, at, b in _timed(plan["scene"], 0, n) for f in q.get("filters", ()) if f["type"] in want]
    if truth.get("treated"):
        near = spans({"matrix", "invert"})
        out["treated"] = float(np.mean([any(abs(a - t[0]) <= 1 and abs(b - t[1]) <= 1 for a, b in near) for t in truth["treated"]]))
    if truth.get("blends"):
        soft_ = [(at, at + q["opacity"]["keys"][-1][0]) for q, at, _ in _timed(plan["scene"], 0, n) if scene.moving(q.get("opacity"))]
        out["blends"] = float(np.mean([any(abs(a - t[0]) <= 3 and abs(b - t[1]) <= 3 for a, b in soft_) for t in truth["blends"]]))
    if truth.get("still"):
        held = []
        for q, at, b in _timed(plan["scene"], 0, n):
            if scene.moving(q.get("time")):
                ks = q["time"]["keys"]
                held += [(at + p[0], at + r[0]) for p, r in zip(ks, ks[1:]) if p[1] == r[1]]
        out["still"] = float(np.mean([any(abs(a - t[0]) <= 2 and abs(b - t[1]) <= 2 for a, b in held) for t in truth["still"]]))
    return out


def _timed(nodes, at, end):
    """Every layer outside parts, with its first and last frame on the reel's own clock."""
    for q in nodes:
        a, b = q.get("span", (0, end - at))
        yield q, at + a, at + b
        yield from _timed(q.get("children", ()), at + a, at + b)
