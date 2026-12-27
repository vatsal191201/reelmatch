"""Find the windows of an edit: which parts of the picture change on their own, which move, and which hold a picture inside a picture.

Nothing here knows any named style. It measures three things and draws conclusions from them:
  hard change   parts of the picture that a frame ago were somewhere else entirely, even after following movement
  seams         straight borders where the picture on one side does not continue on the other
  camera        how the whole picture shifts, turns and scales from one frame to the next
"""
import bisect
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

BLOCK = 3


def flat(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def bars(V):
    """The active part of the frame as (x0, y0, x1, y1) in pixels, and the colour around it. Bars are edges of one unchanging colour."""
    n, h, w = V.shape[:3]
    pick = V[np.linspace(0, n - 1, min(n, 60)).astype(int)].astype(np.float32)
    colour = np.median(np.concatenate([pick[:, 0].reshape(-1, 3), pick[:, -1].reshape(-1, 3)]) if h > w else np.concatenate([pick[:, :, 0].reshape(-1, 3), pick[:, :, -1].reshape(-1, 3)]), 0)
    off = np.abs(pick - colour).max(3)
    rows, cols = np.percentile(off, 90, (0, 2)) > 14, np.percentile(off, 90, (0, 1)) > 14
    if not rows.any() or not cols.any():
        return (0, 0, w, h), (0, 0, 0)
    y, x = np.flatnonzero(rows), np.flatnonzero(cols)
    box = [int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1]
    for i, (full, least) in enumerate(((0, .02 * w), (0, .02 * h), (w, .02 * w), (h, .02 * h))):  # a sliver is compression, not a bar
        if abs(box[i] - full) < max(least, 2):
            box[i] = full
    # Bars are drawn: perfectly even. A sky along the top of every shot is not a bar.
    x0, y0, x1, y1 = box
    for i, strip in enumerate((pick[:, :, :x0], pick[:, :y0], pick[:, :, x1:], pick[:, y1:])):
        if strip.size and (np.percentile(np.abs(strip - np.median(strip, (0, 1, 2))), 95) > 5 or strip.std((1, 2)).mean() > 2.5):
            box[i] = (0, 0, w, h)[i]
    return tuple(box), tuple(float(c) for c in colour)


def changes(V):
    """Per frame, how much each small block differs from the frame before after following movement. Also marks frames that merely repeat."""
    n, h, w = V.shape[:3]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((n, h // BLOCK, w // BLOCK), np.float32)
    held, speed = np.zeros(n, bool), np.zeros(n, np.float32)

    def part(span):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        before = flat(V[span[0] - 1])
        for t in range(*span):
            g = flat(V[t])
            plain = cv2.absdiff(V[t], V[t - 1])
            if plain.mean() < .35 and np.count_nonzero(plain > 8) < .005 * plain.size:
                held[t] = True
            else:
                fl = dis.calc(g, before, None)
                warped = cv2.remap(V[t - 1], xs + fl[..., 0], ys + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                d = np.minimum(cv2.absdiff(warped, V[t]).max(2), plain.max(2))
                out[t] = cv2.resize(d[:h // BLOCK * BLOCK, :w // BLOCK * BLOCK], (w // BLOCK, h // BLOCK), interpolation=cv2.INTER_AREA)
                speed[t] = np.median(np.abs(fl[::4, ::4]).sum(2))
            before = g
    marks = np.linspace(1, n, min(9, n)).astype(int)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(part, [(int(a), int(b)) for a, b in zip(marks, marks[1:]) if b > a]))
    return out, held, speed


def hard(R):
    """Blocks that changed abruptly: far more than they do on neighbouring frames."""
    n = len(R)
    pad = np.pad(np.clip(R, 0, 255).astype(np.uint8), ((4, 4), (0, 0), (0, 0)), "reflect" if n > 5 else "edge")
    usual = np.empty(R.shape, np.uint8)
    for t in range(n):
        usual[t] = np.partition(pad[t:t + 9], 2, 0)[2]
    H = (R > 13) & ((R > 2.2 * usual.astype(np.float32) + 5) | (R > 70))
    k = np.ones((3, 3), np.uint8)
    return np.stack([cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, k) for x in H]).astype(bool)


def bend(mix):
    """Where a soft change really starts and stops within a stretch: (first, last) positions in `mix`, which runs from 0 to 1.

    A camera that keeps moving carries the pictures on towards each other before and after the change, so a stretch found by its ends alone is too long.
    The change is the steep part between two gentle ones: three straight lines, joined, that fit best.
    """
    m = np.asarray(mix, float)
    x, d = np.arange(len(m), dtype=float), len(m) - 1

    def fit(i, j):
        X = np.stack([np.ones(d + 1), x, np.maximum(x - i, 0), np.maximum(x - j, 0)], 1)
        return ((X @ np.linalg.lstsq(X, m, rcond=None)[0] - m) ** 2).sum()
    whole, best = fit(0, d), (np.inf, 0, d)
    for i in range(d - 2):
        for j in range(i + 3, d + 1):
            slope = (m[j] - m[i]) / (j - i)
            outside = max((m[i] - m[0]) / max(i, 1), (m[d] - m[j]) / max(d - j, 1))
            if m[j] - m[i] > .6 and outside < .4 * slope:
                best = min(best, (fit(i, j), i, j))
    return (best[1], best[2]) if best[0] < .5 * whole else (0, d)


def blends(V, most=26):
    """Stretches in which one picture turns gradually into another: [(last clean frame of the first, first clean frame of the second, share of the second per frame)]."""
    n = len(V)
    T = np.stack([cv2.resize(f, (32, 32), interpolation=cv2.INTER_AREA) for f in V]).astype(np.float32).reshape(n, -1)
    found = []
    for d in range(3, min(most, n - 2) + 1):
        A, B = T[:n - d], T[d:]
        D = B - A
        size = np.abs(D).mean(1)
        for a in np.flatnonzero(size > 9):
            q = (D[a] * D[a]).sum()
            mix = (T[a + 1:a + d] - A[a]) @ D[a] / q
            if mix.min() < -.04 or mix.max() > 1.04 or np.diff(np.r_[0, mix, 1]).min() < -.03 or np.diff(np.r_[0, mix, 1]).max() > .45:
                continue
            left = np.abs(T[a + 1:a + d] - A[a] - mix[:, None] * D[a]).mean() / size[a]
            soft = ((mix > .1) & (mix < .9)).mean()
            # The ends must be steadier than the middle, or this is only a shot in motion.
            before = np.abs(T[a] - T[max(0, a - 1)]).mean()
            after = np.abs(T[min(n - 1, a + d + 1)] - T[a + d]).mean()
            step = np.abs(np.diff(T[a:a + d + 1], axis=0)).mean(1)
            if left < .22 and soft > .6 and np.median(step) > 2.2 * max(min(before, after), .4) and np.corrcoef(A[a], B[a])[0, 1] < .75:
                found.append((left - .004 * d, int(a), int(a + d), [round(float(m), 3) for m in mix]))
    keep, looks = [], {}

    def look(t):
        if t not in looks:
            looks[t] = features(flat(V[t]))
        return looks[t]
    for _, a, b, mix in sorted(found):
        if len(looks) < 60 and all(b <= q[0] or a >= q[1] for q in keep):
            got = similarity(look(a), look(b), 2.0)
            if got is None or got[1] < 14 or got[3] < .3:  # the same scene seen a little later is movement, not a change of picture
                keep.append((a, b, mix))
    out = []
    for a, b, mix in sorted(keep):
        i, j = bend([0, *mix, 1])
        if (i, j) != (0, b - a):
            a, b = a + i, a + j
            D = T[b] - T[a]
            mix = [round(float(m), 3) for m in np.clip((T[a + 1:b] - T[a]) @ D / (D * D).sum(), 0, 1)]
        out.append((a, b, mix))
    return out


def wipes(V, R, H, shortest=5, longest=40):
    """Changes from one full picture to the next that travel: a circle that opens, a border that passes over at any angle.

    Returns [(a, b, kind, where, reach)]: on frame a + i the new picture covers everything nearer than reach[i]; `where` is the centre (circle) or the direction (border).
    Each block has one moment at which it changes, and those moments are ordered by distance from a point or along a direction.
    """
    n, h, w = V.shape[:3]
    busy = H.mean((1, 2))
    rows, cols = H.shape[1:]
    ys, xs = (np.mgrid[0:rows, 0:cols] + .5) * BLOCK
    fields = [("circle", (x * w, y * h), np.hypot(xs - x * w, ys - y * h)) for x in (.25, .375, .5, .625, .75) for y in (.25, .375, .5, .625, .75)]
    for turn in range(0, 360, 15):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        fields.append(("border", (c, s), xs * c + ys * s))
    out, runs = [], []
    for low in (.02, .035, .055, .08, .12):  # a camera on the move adds change of its own before and after
        go = np.r_[False, (busy > low) & (busy < .55), False]
        for a, b in np.flatnonzero(go[1:] != go[:-1]).reshape(-1, 2).tolist():
            if shortest <= b - a <= longest and busy[a:b].sum() > .6 and (a, b) not in runs:
                runs.append((a, b))
    for a, b in runs:
        if not any(a < q[1] and b > q[0] for q in out):
            top, when = R[a:b].max(0), R[a:b].argmax(0)
            sure = top > 13
            if sure.mean() < .5:
                continue
            tops, step = [], max(1, int(sure.sum()) // 700)
            for kind, where, D in fields:
                d, q = D[sure], when[sure]
                lo, far = D.min(), np.ptp(D)
                near, end = np.meshgrid(lo + far * np.linspace(-.3, .7, 11), lo + far * np.linspace(.3, 1.4, 12))
                line = (end - near).ravel() > .3 * far
                near, end = near.ravel()[line, None], end.ravel()[line, None]
                off = np.abs(near + (end - near) * q[None, ::step] / (b - a - 1) - d[None, ::step])
                hits = (off < .06 * max(w, h)).mean(1)
                j = int(hits.argmax())
                g = near[j, 0] + (end[j, 0] - near[j, 0]) * np.arange(b - a) / (b - a - 1)
                for _ in range(2):  # it may start gently or slow down: follow what changes on each frame
                    seen = [d[(q == i) & (np.abs(d - g[i]) < .12 * max(w, h))] for i in range(b - a)]
                    ok = np.array([len(v) >= 6 for v in seen])
                    if ok.sum() < 5:
                        break
                    fit = np.polyfit(np.flatnonzero(ok), [np.median(v) for v in seen if len(v) >= 6], 2, w=[len(v) ** .5 for v in seen if len(v) >= 6])
                    new = np.polyval(fit, np.arange(b - a))
                    if np.all(np.diff(new) > 0):
                        g = new
                good = float((np.abs(d - g[q]) < .05 * max(w, h)).mean())
                tops.append((good, kind, where, D, g))
            tops.sort(key=lambda q: -q[0])
            best = (.85, None)
            for good, kind, where, D, g in tops[:4]:  # several centres can explain the moments; the pictures themselves decide
                inside = np.flatnonzero((g > D.min()) & (g < D.max()))
                if good < (.4 if b - a > 8 else .55) or len(inside) < 3 or (D <= g[inside[0]]).mean() > .3 or (D <= g[inside[-1]]).mean() < .7:  # it has to pass over the whole picture
                    continue
                first, last = a + int(inside[0]), min(n - 1, a + int(inside[-1]) + 1)
                tiny_ = lambda f: cv2.resize(cv2.GaussianBlur(f, (0, 0), 3), (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
                A, B, wins = tiny_(V[max(0, first - 1)]), tiny_(V[last]), []
                if np.abs(A - B).mean() < 12:
                    continue
                for i in inside[1:-1]:
                    if min((D <= g[i]).mean(), (D > g[i]).mean()) > .08:
                        now = tiny_(V[a + i])
                        mix = np.where((D <= g[i])[..., None], B, A)
                        wins.append((np.abs(now - mix).mean(), min(np.abs(now - A).mean(), np.abs(now - B).mean())))
                left = np.sum(wins, 0)[0] / max(np.sum(wins, 0)[1], 1e-6) if len(wins) >= 2 else 1
                if left < best[0]:
                    best = (left, (first, last, kind, where, [float(v) for v in g[inside[0]:inside[0] + last - first]]))
            if best[1]:
                out.append(best[1])
    return sorted(out)


def patches(H, least=.006):
    """Connected areas of hard change per frame: (frame, x0, y0, x1, y1, how much of that box changed), in blocks."""
    out = []
    n, h, w = H.shape
    for t in range(n):
        if not H[t].any():
            continue
        m = cv2.morphologyEx(H[t].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for i in range(1, k):
            x, y, bw, bh, a = st[i]
            if a >= least * h * w:
                out.append((t, int(x), int(y), int(x + bw), int(y + bh), a / (bw * bh)))
    return out


def seam(V, frames, axis, at, lo, hi, d=3):
    """How badly the picture fails to continue across a line: about 1 when it continues, well above 2 when it does not. Second value: contrast across it."""
    size = V.shape[2] if axis == "x" else V.shape[1]
    if at - d < 0 or at + d >= size or hi - lo < 4:
        return 9.0, 99.0
    far = min(2 * d + 2, at, size - 1 - at)
    F = V[frames].astype(np.float32)
    take = (lambda i: F[:, lo:hi, i]) if axis == "x" else (lambda i: F[:, i, lo:hi])
    a, b, aa, bb = take(at - d), take(at + d), take(at - far), take(at + far)
    s = np.abs(a - b).mean()
    return float(s / ((np.abs(a - aa).mean() + np.abs(b - bb).mean()) / 2 + 2.5)), float(s)


def runs_across(V, frames, axis, at, lo, hi):
    """Do the light and dark spots along one side of a line go on along its other side? About 1 for one picture, about 0 for two. None when there is nothing to compare."""
    F = V[frames][..., 1].astype(np.float32)
    take = (lambda i: F[:, lo:hi, i]) if axis == "x" else (lambda i: F[:, i, lo:hi])
    size = V.shape[2] if axis == "x" else V.shape[1]
    if at < 3 or at + 3 >= size or hi - lo < 12:
        return None
    a, b = (cv2.blur((take(i) + take(i + 1)) / 2, (3, 1)) for i in (at - 3, at + 1))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    sa, sb = a.std(1), b.std(1)
    use = np.maximum(sa, sb) > 5
    if not use.any():
        return None
    return float(np.mean(((a * b).mean(1) / np.maximum(sa * sb, 9))[use]))


def edge_line(V, frames, axis, at, lo, hi):
    """Share of the line on which there is a step in the picture exactly there."""
    size = V.shape[2] if axis == "x" else V.shape[1]
    F = V[frames].astype(np.int16)
    best = 0
    for i in (at - 1, at, at + 1):
        a, b = max(i - 1, 0), min(i + 1, size - 1)
        d = np.abs(F[:, lo:hi, a] - F[:, lo:hi, b]) if axis == "x" else np.abs(F[:, a, lo:hi] - F[:, b, lo:hi])
        best = max(best, float((d.max(-1) > 9).mean()))
    return best


def recurring(V, found, H, held):
    """Boxes that change on their own again and again, or that appear once and stay: [(x0, y0, x1, y1, times)] in pixels, largest first."""
    n, h, w = V.shape[:3]
    hb, wb = H.shape[1:]
    good = [f for f in found if f[5] > .8 and f[3] - f[1] >= .055 * wb and f[4] - f[2] >= .055 * hb and (f[3] - f[1]) * (f[4] - f[2]) < .93 * wb * hb]
    groups = []
    for t, x0, y0, x1, y1, _ in good:
        for g in groups:
            if np.abs(np.median(g["boxes"], 0) - (x0, y0, x1, y1)).max() <= 1.6:
                g["boxes"].append((x0, y0, x1, y1))
                g["at"].append(t)
                break
        else:
            groups.append({"boxes": [(x0, y0, x1, y1)], "at": [t]})
    out = []
    for g in groups:
        box = [int(round(v * BLOCK)) for v in np.median(g["boxes"], 0)]
        box = [0 if box[0] <= BLOCK else box[0], 0 if box[1] <= BLOCK else box[1], w if box[2] >= w - 2 * BLOCK else box[2], h if box[3] >= h - 2 * BLOCK else box[3]]
        near = sorted({min(n - 1, t + d) for t in g["at"][:10] for d in (0, 1)})
        fits = []
        for i, (axis, size) in enumerate((("x", w), ("y", h), ("x", w), ("y", h))):
            if box[i] in (0, size):
                continue
            lo, hi = (box[1], box[3]) if axis == "x" else (box[0], box[2])
            spots = range(max(2, box[i] - 5), min(size - 2, box[i] + 6))
            s = [round(edge_line(V, near, axis, p, lo, hi), 2) - .001 * abs(p - box[i]) for p in spots]
            box[i] = spots[int(np.argmax(s))]
            fits.append(max(s))
        if not fits:
            continue
        times = sorted(set(g["at"]))
        # Things that move by also change now and then in one place; a window does so with a clean border every time.
        if len(times) >= 2 and times[-1] - times[0] > 1 and min(fits) > .5:
            out.append((*box, len(times)))
            continue
        t = times[0]
        after = [f for f in range(t, min(n, t + 12)) if not held[f]] or [t]
        before = list(range(max(0, t - 5), t))
        side = lambda fr: [edge_line(V, fr, "x" if i % 2 == 0 else "y", box[i], *((box[1], box[3]) if i % 2 == 0 else (box[0], box[2]))) for i in range(4) if box[i] not in (0, (w, h)[i % 2])]
        if len(after) >= 4 and min(side(after)) > .75 and (not before or max(side(before)) < .45):
            out.append((*box, 1))
    return sorted(out, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def always_split(V, H):
    """Borders across the whole picture that are there from start to end, such as a screen split in two."""
    n, h, w = V.shape[:3]
    out = []
    F = V[::max(1, n // 40)].astype(np.int16)
    if np.abs(np.diff(F, axis=0)).mean() < 3:
        return out
    for axis, size, other in (("x", w, h), ("y", h, w)):
        step = np.abs(np.diff(F, axis=2 if axis == "x" else 1)).max(-1) > 10
        run = (step.mean(0) > .75).mean(0 if axis == "x" else 1)
        for s in np.flatnonzero(run > .9):
            if .08 * size < s < .92 * size and seam(V, np.linspace(0, n - 1, 8).astype(int), axis, int(s) + 1, 2, other - 2)[0] > 1.8:
                out.append((0, 0, int(s) + 1, h, 9) if axis == "x" else (0, 0, w, int(s) + 1, 9))
    return out


def standing(V, held):
    """Borders that stand still while what is on either side of them moves on its own: [(axis, position, from, to)] in pixels.

    A window's border is a step in the picture at exactly one place, frame after frame; the borders of things in a scene wander with the camera.
    """
    n, h, w = V.shape[:3]
    pick = [t for t in range(1, n) if not held[t]]
    pick = pick[::max(1, len(pick) // 90)]
    if len(pick) < 8:
        return []
    F = V[pick].astype(np.int16)
    out = []
    for axis, size, other in (("x", w, h), ("y", h, w)):
        d = np.abs(F[:, :, 2:] - F[:, :, :-2]) if axis == "x" else np.abs(F[:, 2:] - F[:, :-2])
        d = (d.max(-1) > 9).mean(0).astype(np.float32)  # share of frames with a step over two pixels
        d = d if axis == "x" else d.T  # rows run along the border, columns across it
        around = np.maximum.reduce([np.roll(d, s, 1) for s in (-7, -6, -5, -4, 4, 5, 6, 7)])
        alone = cv2.blur((np.maximum(d - around, 0) * (d > .45)).astype(np.float32), (1, 9)) > .17
        silent = (np.maximum.reduce([d, np.roll(d, 1, 1), np.roll(d, -1, 1)]) < .55) & (around < .3)  # nothing to see on either side, so nothing against a border there
        for p in range(5, size - 8):
            run = alone[:, p]
            if run.mean() < .1:
                continue
            sure, run = run, run | silent[:, p]
            closed = cv2.morphologyEx(run.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((max(5, int(.09 * other)), 1), np.uint8)).ravel()
            edges = np.flatnonzero(np.diff(np.r_[0, closed, 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                if b - a >= .14 * other and run[a:b].mean() > .5 and sure[a:b].mean() > .4 and (b - a > .85 * other or d[a:b, p][sure[a:b]].mean() > .8):  # a part of the way across, it has to be there nearly always
                    out.append((axis, p + 1, int(a), int(b), float(sure[a:b].mean() * (b - a) / other)))
    keep = []
    for q in sorted(out, key=lambda q: -q[4]):
        if all(q[0] != k[0] or abs(q[1] - k[1]) > 4 or q[2] >= k[3] or q[3] <= k[2] for k in keep):
            keep.append(q)
    # Borders of tiles end at other borders. An edge that ends in the middle of nowhere belongs to the scene.
    lim = {"x": h, "y": w}
    while True:
        def met(q, end):
            if end < .05 * lim[q[0]] or end > .95 * lim[q[0]]:
                return True
            return any(k[0] != q[0] and abs(k[1] - end) < .05 * lim[q[0]] and k[2] - .06 * lim[k[0]] <= q[1] <= k[3] + .06 * lim[k[0]] for k in keep)
        good = [q for q in keep if met(q, q[2]) and met(q, q[3])]
        if len(good) == len(keep):
            break
        keep = good
    frames = np.array(pick)[np.linspace(0, len(pick) - 1, min(10, len(pick))).astype(int)]
    out = []
    for axis, p, a, b, _ in keep:
        k, _ = seam(V, frames, axis, p, a + 2, b - 2)
        on = runs_across(V, frames, axis, p, a + 2, b - 2)
        if k > 1.7 and (on is None or on < .45) and _own_way(V, frames, axis, p, a + 2, b - 2):
            out.append((axis, p, a, b))
    return out


def _own_way(V, frames, axis, at, lo, hi):
    """Do the two sides of a border move or change separately? A still camera on a still wall has straight edges too."""
    votes = []
    for t in frames:
        if t < 1:
            continue
        d = np.abs(V[t].astype(np.int16) - V[t - 1]).max(2)
        size = d.shape[1] if axis == "x" else d.shape[0]
        reach = max(6, size // 16)
        a, b = (d[lo:hi, max(0, at - reach):at - 1], d[lo:hi, at + 1:at + reach]) if axis == "x" else (d[max(0, at - reach):at - 1, lo:hi].T, d[at + 1:at + reach, lo:hi].T)
        if max(a.mean(), b.mean()) < .8:
            continue
        votes.append(max(a.mean(), b.mean()))
    return len(votes) >= 2


def grid_boxes(V, held):
    """The standing borders as boxes with votes, the form `lines` reads."""
    n, h, w = V.shape[:3]
    out = []
    for axis, p, a, b in standing(V, held):
        full = b - a > .8 * (h if axis == "x" else w)
        if axis == "x":
            out.append((0, 0 if full else a, p, h if full else b, 6))
        else:
            out.append((0 if full else a, 0, w if full else b, p, 6))
    return sorted(out, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def lines(V, boxes):
    """Borders that divide the whole region, and the boxes that only divide one of its parts: (x positions, y positions, leftover boxes)."""
    n, h, w = V.shape[:3]
    X, Y, inner, made = [0, w], [0, h], [], []
    near = lambda v, L: any(abs(v - q) <= 4 for q in L)
    votes = {"x": [], "y": []}
    for b in boxes:
        for i in range(4):
            votes["xy"[i % 2]] += [b[i]] * b[4]
    backed = lambda v, axis: sum(abs(q - v) <= 4 for q in votes[axis])
    most = {a: max((backed(v, a) for v in set(votes[a]) if v not in (0, w, h)), default=0) for a in "xy"}
    for x0, y0, x1, y1, times in boxes:
        home = next((m for m in made if x0 >= m[0] - 4 and y0 >= m[1] - 4 and x1 <= m[2] + 4 and y1 <= m[3] + 4), None)
        if home and all(abs(a - b) <= 5 for a, b in zip(home, (x0, y0, x1, y1))):
            continue
        cell = [max(v for v in X if v <= x0 + 4), max(v for v in Y if v <= y0 + 4), min(v for v in X if v >= x1 - 4), min(v for v in Y if v >= y1 - 4)]
        alone = not any(cell[0] + 4 < v < cell[2] - 4 for v in X) and not any(cell[1] + 4 < v < cell[3] - 4 for v in Y)
        whole = cell == [0, 0, w, h]
        if alone and not whole and any(all(abs(a - b) <= 5 for a, b in zip(m, cell)) for m in made):
            inner.append((x0, y0, x1, y1, times))
            continue
        new = [(v, L, a) for v, L, a in ((x0, X, "x"), (x1, X, "x"), (y0, Y, "y"), (y1, Y, "y")) if not near(v, L)]
        if any(backed(v, a) < .12 * most[a] for v, _, a in new):
            continue
        for v, L, _ in new:
            L.append(v)
        made.append((x0, y0, x1, y1))
    return sorted(X), sorted(Y), inner


def moves(V):
    a = V[::max(1, len(V) // 8)].astype(np.int16)
    return np.abs(np.diff(a, axis=0)).mean() > 4


class Piece:
    """One picture in one place: the cells it fills, and when."""

    def __init__(self, cells):
        self.cells = cells  # {(row, column): (first frame, end frame)}
        self.start, self.end = min(a for a, _ in cells.values()), max(b for _, b in cells.values())

    def box(self, X, Y):
        r, c = [k[0] for k in self.cells], [k[1] for k in self.cells]
        return X[min(c)], Y[min(r)], X[max(c) + 1], Y[max(r) + 1]

    @property
    def steady(self):
        r, c = {k[0] for k in self.cells}, {k[1] for k in self.cells}
        whole = len(self.cells) == (max(r) - min(r) + 1) * (max(c) - min(c) + 1)
        return whole and len(set(self.cells.values())) == 1


def real_lines(V, H, X, Y, sure=(), run=15):
    """Keep only dividing lines that visibly break the picture for a stretch of time, and where one side changes while the other goes on.

    A camera swinging about leaves changes along lines that are nowhere in the picture, and a door frame is a line on which nothing is divided. Lines of the boxes in `sure` stay.
    """
    n = len(V)
    step = 1 + n // 900
    at = np.arange(0, n, step)
    run = max(3, min(run, n // 3) // step)

    def holds(axis, line, others):
        i, j = (0, 2) if axis == "x" else (1, 3)
        if any(min(abs(b[i] - line), abs(b[j] - line)) <= 5 for b in sure):
            return True
        on, apart = np.zeros(len(at), bool), np.zeros(n, bool)
        m = line // BLOCK
        for a, b in zip(others, others[1:]):
            a, b = a // BLOCK + 1, max(a // BLOCK + 2, b // BLOCK - 1)
            one, two = (H[:, a:b, max(0, m - 4):m - 1], H[:, a:b, m + 2:m + 5]) if axis == "x" else (H[:, max(0, m - 4):m - 1, a:b], H[:, m + 2:m + 5, a:b])
            if one.size and two.size:
                one, two = one.mean((1, 2)), two.mean((1, 2))
                apart |= [hi > .8 and lo < .05 and seam(V, np.array([t]), axis, line, a * BLOCK, b * BLOCK)[0] > 1.8
                          for t, (hi, lo) in enumerate(zip(np.maximum(one, two), np.minimum(one, two)))]
        for a, b in zip(others, others[1:]):
            for i, t in enumerate(at):
                if not on[i]:
                    k, d = seam(V, np.array([t]), axis, line, a + 2, b - 2)
                    if k > 2.2 and d > 8:  # along most of its length, not just where something in the scene has an edge
                        F = (V[t, a + 2:b - 2] if axis == "x" else V[t, :, a + 2:b - 2].swapaxes(0, 1)).astype(np.int16)
                        on[i] = (np.abs(F[:, line - 3] - F[:, line + 3]).max(1) > 10).mean() > .6
        if len(on) < run:
            return False
        runs = np.flatnonzero(np.convolve(on, np.ones(run), "valid") >= .8 * run)
        return any(apart[max(0, at[r] - 2):at[r + run - 1] + 3].any() for r in runs)
    while True:  # a line that goes takes with it the short stretches it made of the others
        was = X, Y
        X = [v for v in X if v in (X[0], X[-1]) or holds("x", v, Y)]
        Y = [v for v in Y if v in (Y[0], Y[-1]) or holds("y", v, X)]
        if (X, Y) == was:
            return X, Y


def chapters(V, H, X, Y, least=8):
    """Stretches of time in which the dividing lines are there, or not: [first frame, ..., last frame + 1]. One stretch when they never go away.

    A line that is really there breaks the picture somewhere along it on every frame. A picture that runs on across all of them is not divided, whatever comes before or after.
    """
    n = len(V)
    if len(X) * len(Y) <= 4:
        return [0, n]
    whole = np.zeros(n, bool)
    for t in range(n):
        k = [seam(V, np.array([t]), "x", X[c], Y[r] + 2, Y[r + 1] - 2)[0] for c in range(1, len(X) - 1) for r in range(len(Y) - 1)]
        k += [seam(V, np.array([t]), "y", Y[r], X[c] + 2, X[c + 1] - 2)[0] for r in range(1, len(Y) - 1) for c in range(len(X) - 1)]
        whole[t] = np.median(k) < 1.25 and np.percentile(k, 85) < 1.85
    share = H.mean((1, 2))
    edge = lambda t: t in (0, n) or share[t] > .45
    out, t = [0], 0
    while t < n:
        e = t
        while e < n and whole[e]:
            e += 1
        a, b = t, e
        while a < b and not edge(a):
            a += 1
        while b > a and not edge(b):
            b -= 1
        if b - a >= least and b - a < n:
            out += [a, b]
        t = max(e, t) + 1
    return sorted({*out, n})


def another(a, b):
    """Is this plainly a different picture, even though much of it (a pale sky, a white frame) has the same brightness?"""
    a, b = (cv2.resize(x[..., 1], (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32) for x in (a, b))
    a, b = a - a.mean(), b - b.mean()
    return min(a.std(), b.std()) > 8 and float((a * b).mean() / (a.std() * b.std())) < .35


def pieces(V, H, X, Y, cuts=()):
    """Split the picture along the lines, follow each cell through time, and join cells that show one picture."""
    n = len(V)
    segs = {}
    rows, cols = len(Y) - 1, len(X) - 1
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = Y[r] // BLOCK, -(-Y[r + 1] // BLOCK), X[c] // BLOCK, -(-X[c + 1] // BLOCK)
            pad = 1 if min(y1 - y0, x1 - x0) > 6 else 0
            share = H[:, y0 + pad:y1 - pad, x0 + pad:x1 - pad].mean((1, 2))
            at = [0]
            for t in range(1, n):
                if (share[t] > .5 or t in cuts or share[t] > .12 and another(*V[t - 1:t + 1, Y[r]:Y[r + 1], X[c]:X[c + 1]])) and t > at[-1]:
                    at.append(t)
            segs[r, c] = [(a, b) for a, b in zip(at, [*at[1:], n])]
    nodes = [(cell, s) for cell, ss in segs.items() for s in ss]
    index = {x: i for i, x in enumerate(nodes)}
    joins = []
    for (r, c), ss in segs.items():
        for dr, dc in ((0, 1), (1, 0)):
            other = (r + dr, c + dc)
            if other not in segs:
                continue
            for s in ss:
                for q in segs[other]:
                    a, b = max(s[0], q[0]), min(s[1], q[1])
                    if a >= b:
                        continue
                    frames = np.unique(np.linspace(a, b - 1, min(6, b - a)).astype(int))
                    if dc:
                        k, dist = seam(V, frames, "x", X[c + 1], Y[r] + 2, Y[r + 1] - 2)
                    else:
                        k, dist = seam(V, frames, "y", Y[r + 1], X[c] + 2, X[c + 1] - 2)
                    twins = s == q
                    if not (k < 1.75 and (dist > 5 or twins) or twins and k < 2.6):
                        continue
                    on = runs_across(V, frames, *(("x", X[c + 1], Y[r] + 2, Y[r + 1] - 2) if dc else ("y", Y[r + 1], X[c] + 2, X[c + 1] - 2)))
                    if k < 1.3 or (k < 1.75 if on is None else on > .3):
                        joins.append((k - .5 * twins, index[(r, c), s], index[other, q]))
    root = list(range(len(nodes)))
    held = {i: {nodes[i][0]: [nodes[i][1]]} for i in root}

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    for _, i, j in sorted(joins):
        a, b = find(i), find(j)
        if a == b:
            continue
        if any(cell in held[a] and held[a][cell] != v for cell, v in held[b].items()):
            continue  # one place cannot show the same picture twice in two different runs
        root[b] = a
        held[a] = {**held[a], **held[b]}
    out = [Piece({cell: v[0] for cell, v in held[i].items()}) for i in range(len(nodes)) if find(i) == i]
    return sorted(out, key=lambda p: (p.start, p.box(X, Y)[1], p.box(X, Y)[0]))


# ---------- the camera ----------

def features(g, most=600):
    return cv2.SIFT_create(most, contrastThreshold=.012).detectAndCompute(g, None)


def similarity(a, b, limit=1.5):
    """Shift, turn and scale that carries picture a onto b: (2x3 matrix, matches that agree, spread of those matches 0..1)."""
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return None
    m = [p[0] for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    if len(m) < 8:
        return None
    P, Q = np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m])
    M, ok = cv2.estimateAffinePartial2D(P, Q, ransacReprojThreshold=limit, maxIters=3000, confidence=.995)
    if M is None or ok.sum() < 8:
        return None
    good = P[ok.ravel() > 0]
    return M, int(ok.sum()), float(min(np.ptp(good[:, 0]), np.ptp(good[:, 1]))), float(ok.mean())


def size_of(M):
    return float(np.hypot(M[0, 0], M[1, 0]))


def turn_of(M):
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


def frame_edges(f, M, w, h):
    """How badly the new picture fails to continue across the old one's border, per visible side (as in `seam`)."""
    pts = cv2.transform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), M)[0]
    I = f.astype(np.float32)
    out = []
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        normal = np.float32([(b - a)[1], -(b - a)[0]]) / max(np.linalg.norm(b - a), 1e-6)
        s = np.linspace(.04, .96, 60)[:, None]
        p = a + (b - a) * s
        inside = (p[:, 0] > 7) & (p[:, 0] < w - 7) & (p[:, 1] > 7) & (p[:, 1] < h - 7)
        if inside.mean() < .5:
            continue
        p = p[inside]
        look = lambda q: cv2.remap(I, q[:, 0].reshape(-1, 1).astype(np.float32), q[:, 1].reshape(-1, 1).astype(np.float32), cv2.INTER_LINEAR)[:, 0]
        o, i_, oo, ii = look(p + 2 * normal), look(p - 2 * normal), look(p + 6 * normal), look(p - 6 * normal)
        out.append(float(np.abs(o - i_).mean() / ((np.abs(o - oo).mean() + np.abs(i_ - ii).mean()) / 2 + 2.5)))
    return out


def nests(V, held, H):
    """Moments when the whole picture so far shrinks to a card inside a new picture, and how the card and its surroundings move afterwards.

    Returns [{start, end, path: {frame: [x, y, w, h] as shares of the frame}}], the box of the former picture on every frame until the next such moment.
    """
    n, h, w = V.shape[:3]
    poses = [t for t in range(n) if t == 0 or not held[t]]
    out, now = [], None
    share = H.mean((1, 2))
    # A new surround shows as change along the edges of the frame, on most sides at once.
    rim = np.stack([H[:, :3].mean((1, 2)), H[:, -3:].mean((1, 2)), H[:, :, :3].mean((1, 2)), H[:, :, -3:].mean((1, 2))], 1)
    likely = np.sort(rim, 1)[:, 1] > .3
    slow = _slow_starts(V, poses)
    if not likely[1:].any() and not slow:
        return []
    pool = ThreadPoolExecutor(4)
    feats = {}

    def feat(t):
        if t not in feats:
            for old in [k for k in feats if k < t - 40]:
                del feats[old]
            i = bisect.bisect_left(poses, t)
            for q in poses[i:i + (8 if now is not None else 1)]:
                feats.setdefault(q, pool.submit(lambda q=q: features(flat(V[q]))))
        return feats[t].result()
    for a, b in zip(poses, poses[1:]):
        big = share[b] > .1
        if b in slow and (now is None or b - now["start"] > 3):  # it starts so gently that the first frames alone prove nothing
            got = similarity(features(flat(V[a])), features(flat(V[slow[b]])), 2.0)
            if got and got[1] >= 10 and size_of(got[0]) < .93 and abs(turn_of(got[0])) < 3:
                sides = frame_edges(V[slow[b]], got[0], w, h)
                if len(sides) >= 2 and np.mean(sides) > 1.7:
                    first = similarity(feat(a), feat(b))
                    now = close(out, now, b)
                    now = {"start": b, "M": np.vstack([first[0], [0, 0, 1]]) if first else np.eye(3), "path": {}}
                    now["path"][b] = _box(now["M"], w, h)
                    continue
        if now is None and not (big and likely[b]):
            continue
        got = similarity(feat(a), feat(b))
        if got is None or got[1] < 10:
            if share[b] > .6:
                now = close(out, now, b)
            continue
        M, count, spread, agree = got
        k = size_of(M)
        corners_ = cv2.transform(np.float32([[[0, 0], [w, h]]]), M)[0]
        inside = corners_[0].min() > -.03 * w and corners_[1][0] < 1.03 * w and corners_[1][1] < 1.03 * h
        if big and .1 < k < .95 and inside and not (now is not None and any(now["start"] == q for q in slow) and b <= slow[now["start"]]) and abs(turn_of(M)) < 3 and spread > .15 * min(h, w):
            sides = frame_edges(V[b], M, w, h)
            if len(sides) >= 2 and np.mean(sides) > 1.9 and min(sides) > .9:
                now = close(out, now, b)
                now = {"start": b, "M": np.vstack([M, [0, 0, 1]]), "path": {}, "misses": 0}
                now["path"][b] = _box(now["M"], w, h)
                continue
        if now is not None:
            if share[b] > .75 and agree < .25:
                now = close(out, now, b)
                continue
            now["M"] = np.vstack([M, [0, 0, 1]]) @ now["M"]
            now["path"][b] = _box(now["M"], w, h)
    pool.shutdown()
    close(out, now, n)
    return out


def _slow_starts(V, poses):
    """Moments from which the whole picture keeps getting smaller: {first frame: a frame by which it is clearly smaller}."""
    h, w = V.shape[1:3]
    k = 240 / max(h, w)
    size = max(8, round(w * k)), max(8, round(h * k))
    G = [cv2.resize(flat(V[t]), size, interpolation=cv2.INTER_AREA) for t in poses]
    with ThreadPoolExecutor(4) as pool:
        S = [1.0 if m is None else size_of(m) for m in pool.map(_step, G, G[1:])]
    out, i = {}, 0
    while i < len(S):
        if S[i] > .9975:
            i += 1
            continue
        j, total, seen = i, 1.0, None
        while j < len(S) and (j == i or poses[j + 1] - poses[j] <= 3) and (S[j] < .9985 or j + 1 < len(S) and S[j + 1] < .9985) and S[j] < 1.003:
            total *= S[j]
            j += 1
            if total < .82 and seen is None:
                seen = j
        if total < .88 and j - i < 60:
            out[poses[i + 1]] = poses[seen or j]
        i = max(j, i + 1)
    return out


def _box(M, w, h):
    a, b = M @ [0, 0, 1], M @ [w, h, 1]
    return [float(a[0] / w), float(a[1] / h), float((b[0] - a[0]) / w), float((b[1] - a[1]) / h)]


def close(out, now, t):
    if now is not None:
        out.append({"start": now["start"], "end": t, "path": now["path"]})
    return None


# ---------- windows that move ----------

def steps(f, thr=14):
    I = f.astype(np.int16)
    h, w = f.shape[:2]
    v, u = np.zeros((h, w), bool), np.zeros((h, w), bool)
    v[:, 1:-1] = np.abs(I[:, 2:] - I[:, :-2]).max(2) > thr
    u[1:-1] = np.abs(I[2:] - I[:-2]).max(2) > thr
    v[:, [0, -1]] = True
    u[[0, -1]] = True
    return v, u


def rectangles(f, least=.1, need=.72, most=10):
    """Level rectangles whose whole border is a step in the picture: [(support, x0, y0, x1, y1)]."""
    h, w = f.shape[:2]
    v, u = steps(f)
    cv_, cu = np.zeros((h + 1, w), np.int32), np.zeros((h, w + 1), np.int32)
    cv_[1:], cu[:, 1:] = np.cumsum(v, 0), np.cumsum(u, 1)
    L = max(6, int(least * h))
    win = (cv_[L:] - cv_[:-L]).max(0) / L
    xs = []
    for x in np.flatnonzero(win > .88):
        if xs and x - xs[-1] < 3:
            if win[x] > win[xs[-1]]:
                xs[-1] = x
            continue
        xs.append(int(x))
    xs = sorted({0, w - 1} | set(sorted(xs, key=lambda x: -cv_[-1, x])[:26]))
    found = []
    for i, a in enumerate(xs):
        for b in xs[i + 1:]:
            if b - a < least * w:
                continue
            row = (cu[:, b] - cu[:, a]) / (b - a)
            ys = np.flatnonzero((row > need) & (row >= np.r_[0, row[:-1]]) & (row > np.r_[row[1:], 0]) | (np.arange(h) == 0) | (np.arange(h) == h - 1))
            if len(ys) < 2:
                continue
            c, d = np.meshgrid(ys, ys, indexing="ij")
            c, d = c[(d - c) >= least * h], d[(d - c) >= least * h]
            if not len(c):
                continue
            s = np.minimum(np.minimum((cv_[d, a] - cv_[c, a]) / (d - c), (cv_[d, b] - cv_[c, b]) / (d - c)), np.minimum(row[c], row[d]))
            for j in np.flatnonzero(s > need):
                if not (a == 0 and b == w - 1 and c[j] == 0 and d[j] == h - 1):
                    found.append((float(s[j]), a, int(c[j]), b, int(d[j])))
    found.sort(key=lambda r: -(r[0] + .2 * ((r[3] - r[1]) * (r[4] - r[2]) / (w * h)) ** .5))
    keep = []
    for r in found:
        if all(max(abs(r[i] - q[i]) for i in (1, 2, 3, 4)) > 3 for q in keep):
            keep.append(r)
        if len(keep) == most:
            break
    return keep


def rounds(f, least=.12, need=.8, most=4):
    """Circles whose whole edge is a step in the picture, as their boxes."""
    h, w = f.shape[:2]
    got = cv2.HoughCircles(cv2.GaussianBlur(flat(f), (5, 5), 0), cv2.HOUGH_GRADIENT, 1.5, 6, param1=60, param2=22, minRadius=int(least * h / 2), maxRadius=int(.7 * h))
    if got is None:
        return []
    I, a, out = f.astype(np.int16), np.linspace(0, 2 * np.pi, 72, endpoint=False), []

    def step(x, y, r):
        """The step in the picture all along a circle: (is any of it visible, share of it that is a clear step, how clear on average)."""
        p = lambda q: (np.clip(np.round(y + q * np.sin(a)), 0, h - 1).astype(int), np.clip(np.round(x + q * np.cos(a)), 0, w - 1).astype(int))
        seen = (x + r * np.cos(a) > 1) & (x + r * np.cos(a) < w - 2) & (y + r * np.sin(a) > 1) & (y + r * np.sin(a) < h - 2)
        if seen.mean() < .4:
            return False, 0., 0.
        d = np.abs(I[p(r + 1.5)] - I[p(r - 1.5)]).max(1)[seen]
        return True, float((d > 16).mean()), float(np.minimum(d, 80).mean())
    for cx, cy, r in got[0][:14]:
        best = (0, None)
        for dr in (-2, -1, 0, 1, 2):
            ok, s, _ = step(cx, cy, r + dr)
            if ok:
                best = max(best, (s, r + dr), key=lambda x: x[0])
        if best[0] > need:
            # The first guess is a pixel or three out, differently on every frame, which looks like a shaking window. Settle on the edge itself.
            at, size = np.float64([cx, cy, best[1]]), 1.0
            now = step(*at)[2]
            for _ in range(12):
                near = [(step(*(at + size * np.array(q)))[2], tuple(at + size * np.array(q))) for q in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
                top = max(near)
                if top[0] > now + .01:
                    now, at = top[0], np.float64(top[1])
                elif size == 1:
                    size = .5
                else:
                    break
            (x, y, r) = at
            out.append((best[0], float(x - r), float(y - r), float(x + r), float(y + r)))
    return sorted(out, reverse=True)[:most]


def chains(per_frame, reach, longest_gap=2):
    """Link boxes from frame to frame into tracks that move smoothly: [{frame: box}]."""
    live, done = [], []
    for t, boxes in per_frame:
        free = list(boxes)
        for c in sorted(live, key=lambda c: -len(c)):
            last = max(c)
            older = [k for k in c if k < last]
            v = (np.subtract(c[last][1:], c[older[-1]][1:]) / (last - older[-1])) if older else np.zeros(4)
            want = np.add(c[last][1:], v * (t - last))
            best = min(free, key=lambda b: np.abs(np.subtract(b[1:], want)).max(), default=None)
            if best is not None and np.abs(np.subtract(best[1:], want)).max() < reach * (1 if older else 2.2):
                c[t] = best
                free.remove(best)
        done += [c for c in live if t - max(c) > longest_gap]
        live = [c for c in live if t - max(c) <= longest_gap] + [{t: b} for b in free]
    return done + live


def movers(V, held, quiet, least=6, cuts=()):
    """Windows that travel or grow over something else. `quiet` marks frames where a card or tile already explains what happens.

    A window differs from an object in the scene: its border moves while the picture inside, or the picture outside, does not move with it.
    """
    n, h, w = V.shape[:3]
    k = 240 / max(h, w)
    size = max(8, round(w * k)), max(8, round(h * k))
    small = {t: cv2.resize(V[t], size, interpolation=cv2.INTER_AREA) for t in range(n) if not held[t] and not quiet[t]}
    out = []
    grey = {t: flat(f) for t, f in small.items()}
    for shape, find in (("rect", rectangles), ("ellipse", rounds)):
        if find is rounds:  # a glance at every third frame first: most reels have no round windows
            glance = [t for t in list(small)[::3] if rounds(small[t])]
            near = {q for t in glance for q in range(t - 3, t + 4)} if len(glance) >= 2 else set()
        else:
            near = set(small)
        with ThreadPoolExecutor(4) as pool:
            boxes = list(pool.map(lambda t: find(small[t]) if t in near else [], small))
        found = []
        for c in chains(list(zip(small, boxes)), .035 * max(size)):
            parts = {}
            for t in c:  # when everything changes at once, whatever is there afterwards is something else
                parts.setdefault(bisect.bisect_right(cuts, t), {})[t] = c[t]
            found += parts.values()
        for c in found:
            ts = sorted(c)
            if len(ts) < least:
                continue
            B = np.float64([c[t][1:] for t in ts])
            if np.ptp(B, 0).max() / max(size) < .04:
                continue
            rough = np.abs(np.diff(B, 2, axis=0)).max(1) if len(B) > 2 else np.zeros(1)
            if np.median(rough) > .012 * max(size):
                continue
            if shape == "ellipse" and _even(small, c, ts):  # a ball or the sun, not a window
                continue
            inside, outside = _goes_along(grey, c, ts, shape)
            known = [v for v in (inside, outside) if v is not None]
            if inside is None or min(known) > .3:  # nothing to follow inside is a flat patch of the scene, not a picture
                continue
            if shape == "rect" and not _cuts_through(V, c, ts, k):
                continue
            if shape == "ellipse" and _a_face(V, c, k):
                continue
            c = _extend(small, _widen(small, c) if shape == "rect" else c, shape, .55 if shape == "rect" else .85, cuts)
            if shape == "rect" and _in_a_corner(c, *size):
                continue
            out.append({"shape": shape, "start": min(c), "end": max(c) + 1, "support": float(np.mean([c[t][0] for t in ts])), "along": inside is not None and inside > .5,
                        "area": float(np.median((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))) / (size[0] * size[1]), "inside": inside or 0,
                        "path": {t: _finer(V[t], [v / k for v in c[t][1:]], shape) for t in sorted(c)}})
    out.sort(key=lambda m: -(m["support"] ** 2 * len(m["path"]) ** .5 * (1 + m["inside"]) * (.2 + m["area"] ** .5)))
    keep = []
    for m in out:
        def clash(q):
            """Boxes that share borders, or lie on each other, are one window seen twice."""
            both = [t for t in m["path"] if t in q["path"]]
            if not both:
                return False
            hits = 0
            for t in both:
                a, b = m["path"][t], q["path"][t]
                shared = sum(min(abs(a[i] - b[i % 2]), abs(a[i] - b[i % 2 + 2])) < .02 * max(w, h) for i in range(4) if 2 < a[i] < (w, h)[i % 2] - 2)
                i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                area = lambda r: max(1.0, (r[2] - r[0]) * (r[3] - r[1]))
                hits += shared >= 1 or i > .5 * min(area(a), area(b))
            return hits > .3 * len(both)
        if not any(clash(q) for q in keep):
            keep.append(m)
        if len(keep) >= 6:
            break
    return keep


def _a_face(V, c, k):
    """Is this round thing somebody's head? Then the finder of faces sees a face of about its size in its place."""
    from .footage import faces
    h, w = V.shape[1:3]
    ts = sorted(c)
    hits = []
    for t in ts[::max(1, len(ts) // 7)]:
        area, x, y = faces(cv2.cvtColor(V[t], cv2.COLOR_BGR2GRAY))
        x0, y0, x1, y1 = (v / k for v in c[t][1:])
        size = (area * w * h) ** .5 / max(1.0, ((x1 - x0) * (y1 - y0)) ** .5)
        hits.append(.72 < size < 1.5 and x0 < x * w < x1 and y0 < y * h < y1)
    return np.mean(hits) >= .4


def leaning(V, H, least=8):
    """Four-sided pictures that lie at an angle, such as photographs dropped on a table: [{start, end, turn, corners, at: {frame: (cx, cy, width, height, turn)}}], in order of arrival.

    One counts when its outline is plain to see for a while. It is then taken to stay until most of its place changes at once.
    """
    n, h, w = V.shape[:3]
    live, done = [], []

    def quads(t):
        out = []
        edge = cv2.dilate(cv2.Canny(cv2.GaussianBlur(V[t], (3, 3), 0), 60, 140), np.ones((3, 3), np.uint8))
        for c in (*cv2.findContours(cv2.bitwise_not(edge), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], *cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]):
            if cv2.contourArea(c) < .035 * w * h:
                continue
            (cx, cy), (a, b), turn = cv2.minAreaRect(c)
            lean = (turn + 45) % 90 - 45
            if abs(turn - lean) % 180 > 45:
                a, b = b, a
            if min(a, b) >= .2 * min(w, h) and max(a, b) < 2.4 * min(a, b) and cv2.contourArea(cv2.convexHull(c)) > .93 * a * b and a * b < .8 * w * h:
                out.append((cx, cy, a, b, lean))
        return sorted(out, key=lambda q: -q[2] * q[3])
    with ThreadPoolExecutor(4) as pool:
        seen = list(pool.map(quads, range(n)))
    for t in range(n):
        for q in seen[t]:
            p = next((p for p in live if np.hypot(p["at"][max(p["at"])][0] - q[0], p["at"][max(p["at"])][1] - q[1]) < .07 * max(w, h) and abs(p["at"][max(p["at"])][4] - q[4]) < 7
                      and .7 < p["at"][max(p["at"])][2] * p["at"][max(p["at"])][3] / (q[2] * q[3]) < 1.45), None)
            if p is None:
                live.append({"at": {t: q}})
            elif t not in p["at"]:  # the largest outline on a frame is the frame around the picture
                p["at"][t] = q
        done += [p for p in live if t - max(p["at"]) > 6]
        live = [p for p in live if t - max(p["at"]) <= 6]
    cards = []
    for p in done + live:
        ts = sorted(p["at"])
        calm = np.median([p["at"][t] for t in ts], 0)
        if ts[-1] - ts[0] >= least and len(ts) > .5 * (ts[-1] - ts[0]) and abs(calm[4]) >= 3.5:
            cards.append({"start": ts[0], "end": ts[-1] + 1, "at": p["at"], "calm": calm})
    cards.sort(key=lambda c: (c["start"], -c["calm"][2] * c["calm"][3]))
    out = []
    for c in cards:  # a frame around a picture gives two outlines
        q = next((q for q in out if np.hypot(*(q["calm"][:2] - c["calm"][:2])) < .06 * max(w, h) and abs(q["calm"][4] - c["calm"][4]) < 3 and q["start"] - 6 <= c["start"] <= q["end"] + 6), None)
        if q:
            big, small = (q, c) if q["calm"][2] * q["calm"][3] >= c["calm"][2] * c["calm"][3] else (c, q)
            q["at"] = {**{t: v for t, v in small["at"].items() if min(big["at"]) > t and v[2] * v[3] > .9 * big["calm"][2] * big["calm"][3]}, **big["at"]}
            q["calm"], q["end"] = big["calm"], max(q["end"], c["end"])
            q["start"] = min(q["at"])
        else:
            out.append(c)
    rows, cols = H.shape[1:]

    def place(q):
        m = np.zeros((rows, cols), np.uint8)
        cv2.fillPoly(m, [np.round(cv2.boxPoints(((q[0] / BLOCK, q[1] / BLOCK), (q[2] / BLOCK * .9, q[3] / BLOCK * .9), q[4]))).astype(np.int32)], 1)
        return m > 0
    moved = lambda t: cv2.resize((cv2.absdiff(V[t], V[t - 1]).max(2) > 26).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > .4
    for i, c in enumerate(out):
        mine, hidden = place(c["calm"]), np.zeros((rows, cols), bool)
        for t in range(c["end"], n):
            for o in out:
                if o is not c and o["start"] - 4 <= t < o["end"] and o["start"] > c["start"]:
                    hidden |= place(o["calm"])
            left = mine & ~hidden
            if left.sum() < .1 * mine.sum() or moved(t)[left].mean() > .55:
                break
            c["end"] = t + 1
        c["place"], c["cuts"] = mine, []
        for t in range(c["start"] + 6, c["end"]):  # another picture in the same frame
            if t in c["at"] and t - 1 in c["at"] and moved(t)[mine & ~hidden].mean() > .55 and t - (c["cuts"] or [0])[-1] > 3:
                c["cuts"].append(t)
        ring = cv2.dilate(mine.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for t in range(c["start"] - 1, max(-1, c["start"] - 9), -1):  # it was already there while it moved into place
            if H[t][ring].mean() < .12:
                break
            c["start"] = t
        c["turn"], c["corners"] = float(c["calm"][4]), [[round(float(x / w), 3), round(float(y / h), 3)] for x, y in cv2.boxPoints((tuple(c["calm"][:2]), tuple(c["calm"][2:4]), c["calm"][4]))]
    return sorted(out, key=lambda c: c["start"])


def _detail(f):
    return np.abs(cv2.Laplacian(cv2.GaussianBlur(f.astype(np.float32), (3, 3), 0), cv2.CV_32F)).mean(2)


def insets(V, H, least=6):
    """Stretches in which a sharp picture lies in front of a soft one, usually its own blurred copy: [{start, end, path: {frame: [x0, y0, x1, y1]}, own}].

    Such a window often stands still, so nothing about it moves; what gives it away is that the detail stops all along its border.
    """
    n, h, w = V.shape[:3]
    k = 240 / max(h, w)
    size = max(8, round(w * k)), max(8, round(h * k))
    edges = [0, *(int(t) for t in np.flatnonzero(H.mean((1, 2)) > .5) if t), n]
    out = []
    for a, b in zip(edges, edges[1:]):
        if b - a < least:
            continue
        tries = []
        for t in np.unique(np.linspace(a, b - 1, 7).astype(int)[1:-1]):
            f = cv2.resize(V[t], size, interpolation=cv2.INTER_AREA)
            d = _detail(f)
            for r in sorted(rectangles(f, .25, .5), key=lambda r: (r[1] - r[3]) * (r[4] - r[2])):  # the largest: lines inside the picture make smaller ones
                x0, y0, x1, y1 = r[1:]
                rests = sum((x0 < 2, y0 < 2, x1 > size[0] - 3, y1 > size[1] - 3))
                if rests > 2 or (x0 < 2 or x1 > size[0] - 3) and (y0 < 2 or y1 > size[1] - 3):  # out of focus things behind a near one do that
                    continue
                outer = np.ones(d.shape, bool)
                outer[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4] = False
                inner = d[y0 + 4:max(y0 + 5, y1 - 3), x0 + 4:max(x0 + 5, x1 - 3)]
                if outer.mean() < .06 or not inner.size or f[outer].std() < 3:
                    continue
                if not (np.median(inner) > .9 and np.percentile(inner, 60) > 3.5 * np.percentile(d[outer], 75)):
                    continue
                e, sharp = max(4, size[0] // 24), np.percentile(inner, 60)  # detail right up to every border, and none just past it
                strips = [(d[y0 + 3:y1 - 2, x0 + 3:x0 + 3 + e], d[y0:y1, max(0, x0 - 3 - e):max(0, x0 - 3)]), (d[y0 + 3:y0 + 3 + e, x0 + 3:x1 - 2], d[max(0, y0 - 3 - e):max(0, y0 - 3), x0:x1]),
                          (d[y0 + 3:y1 - 2, x1 - 2 - e:x1 - 2], d[y0:y1, x1 + 4:x1 + 4 + e]), (d[y1 - 2 - e:y1 - 2, x0 + 3:x1 - 2], d[y1 + 4:y1 + 4 + e, x0:x1])]
                if all(np.percentile(i, 60) > (2 * np.percentile(o, 60) + .1 if o.size else .3 * sharp) and (not o.size or np.percentile(o, 75) < .4 * sharp) for i, o in strips):  # a sky may be smooth, but never as smooth as the blur
                    tries.append((t, r))
                    break
        if len(tries) < 3:
            continue
        near = [sum(max(abs(p[1][i] - q[1][i]) for i in (1, 2, 3, 4)) < .06 * max(size) for q in tries) for p in tries]
        if max(near) < 3:
            continue
        t0, r0 = tries[int(np.argmax(near))]
        small = {t: cv2.resize(V[t], size, interpolation=cv2.INTER_AREA) for t in range(a, b)}
        c = _extend(small, {t0: r0}, "rect", .4)
        if len(c) < .6 * (b - a):
            continue
        path = {t: _finer(V[t], [v / k for v in c[t][1:]], "rect") for t in sorted(c)}
        x0, y0, x1, y1 = (int(round(v)) for v in path[t0])
        soft = lambda q: cv2.GaussianBlur(cv2.resize(q, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 5)
        pic = V[t0, y0 + 2:y1 - 2, x0 + 2:x1 - 2]
        ph, pw = pic.shape[:2]  # the same picture, filling the frame
        kw, kh = min(pw, ph * w / h), min(ph, pw * h / w)
        fill = pic[int((ph - kh) / 2):int((ph + kh) / 2), int((pw - kw) / 2):int((pw + kw) / 2)]
        A, B = soft(fill), soft(V[t0])
        ring = cv2.resize(np.uint8([[1]]), (64, 64)) > 0
        ring[int(y0 / h * 64):int(np.ceil(y1 / h * 64)), int(x0 / w * 64):int(np.ceil(x1 / w * 64))] = False
        A, B = A[ring] - A[ring].mean(0), B[ring] - B[ring].mean(0)
        same = float((A * B).sum() / max(np.sqrt((A ** 2).sum() * (B ** 2).sum()), 1e-6))
        tone = np.abs(np.median(soft(fill)[ring], 0) - np.median(soft(V[t0])[ring], 0)).max()
        out.append({"start": a, "end": b, "path": path, "own": same > .3 or tone < 40, "at": int(t0), "blur": _softness(fill, V[t0], ring)})
    return out


def _softness(fill, f, ring):
    """How far the backdrop is blurred, as a share of the picture's height."""
    h, w = 160, max(8, round(160 * f.shape[1] / f.shape[0]))
    out = cv2.resize(ring.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    want = np.median(_detail(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))[out])
    base = cv2.resize(fill, (w, h), interpolation=cv2.INTER_AREA)
    return min((.008, .012, .018, .025, .035, .05, .07), key=lambda s: abs(math.log(max(np.median(_detail(cv2.GaussianBlur(base, (0, 0), s * h))[out]), 1e-3) / max(want, 1e-3))))


def _in_a_corner(c, w, h):
    """A door, a pane or a shoulder at the corner of the scene rests on two sides of the frame and only stirs. A window that comes in from there covers ground."""
    B = np.float64([c[t][1:] for t in sorted(c)])
    rests = [np.mean(B[:, i] < 2) > .8 if i < 2 else np.mean(B[:, i] > (w, h)[i % 2] - 4) > .8 for i in range(4)]
    if not ((rests[0] or rests[2]) and (rests[1] or rests[3])):
        return False
    goes = np.ptp(np.percentile(B, (4, 96), axis=0), 0) / (w, h, w, h)
    return max((g for g, r in zip(goes, rests) if not r), default=0) < .25


def _step(ga, gb):
    """How the picture as a whole goes from one frame to the next, from its corners: 2x3 matrix or None."""
    p = cv2.goodFeaturesToTrack(ga, 200, .01, 5)
    if p is None or len(p) < 12:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(15, 15), maxLevel=3)
    ok = ok.ravel() > 0
    if ok.sum() < 12:
        return None
    M, good = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=.7)
    return M if M is not None and good.sum() > .3 * ok.sum() else None


def _goes_along(grey, c, ts, shape):
    """How many of the picture's own points move the way the border does: (share inside, share outside), None where there is nothing to follow."""
    votes = {True: [], False: []}
    a = ts[0]
    for b in ts[1:]:
        p, q = np.float64(c[a][1:]), np.float64(c[b][1:])
        far = np.abs(q - p).max()
        if far < 2.5:
            if b - a > 8:
                a = b
            continue
        ga, gb = grey[a], grey[b]
        h, w = ga.shape
        # Sides that rest on the edge of the frame say nothing about where the window goes.
        free = [2 < v < lim - 3 for v, lim in zip(p, (w, h, w, h))]
        pts = cv2.goodFeaturesToTrack(ga, 260, .006, 4)
        if pts is not None and any(free):
            got, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(13, 13), maxLevel=3)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, got, None, winSize=(13, 13), maxLevel=3)
            pts, got, back = pts[:, 0], got[:, 0], back[:, 0]
            good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(pts - back).max(1) < 1)
            for x in (0, 1):  # across, then down
                sides = [i for i in (x, x + 2) if free[i]]
                if not sides:
                    continue
                if len(sides) == 2:
                    want = q[x] + (pts[:, x] - p[x]) * (q[x + 2] - q[x]) / max(p[x + 2] - p[x], 1) - pts[:, x]
                else:
                    want = np.full(len(pts), q[sides[0]] - p[sides[0]])
                near = np.where(np.abs(pts[:, x] - p[sides[0]]) <= np.abs(pts[:, x] - p[sides[-1]]), q[sides[0]] - p[sides[0]], q[sides[-1]] - p[sides[-1]])  # outside, the closest border counts
                m = got[:, x] - pts[:, x]
                fits, fits_out = (np.abs(m - g) < .3 * np.abs(g) + .5 for g in (want, near))
                if shape == "ellipse":
                    d = np.hypot(pts[:, 0] - (p[0] + p[2]) / 2, pts[:, 1] - (p[1] + p[3]) / 2) / max((p[2] - p[0]) / 2, 1)
                    in_, out_ = d < .85, (d > 1.15) & (d < 2.2)
                else:
                    in_ = (pts[:, 0] > p[0] + 4) & (pts[:, 0] < p[2] - 4) & (pts[:, 1] > p[1] + 4) & (pts[:, 1] < p[3] - 4)
                    out_ = (pts[:, 0] < p[0] - 4) | (pts[:, 0] > p[2] + 4) | (pts[:, 1] < p[1] - 4) | (pts[:, 1] > p[3] + 4)
                for side, here, g, f in ((True, in_, want, fits), (False, out_, near, fits_out)):
                    here = here & (np.abs(g) > 1.5)
                    if here.sum() >= 5 and (here & good).sum() >= 3:
                        votes[side].append(float(f[here & good].mean()))
        a = b
    return tuple(float(np.mean(votes[s])) if len(votes[s]) >= 2 else None for s in (True, False))


def _cuts_through(V, c, ts, k):
    """Does the picture really stop at the moving borders? A wave or a row of windows makes a line too, but goes on beyond it."""
    h, w = V.shape[1:3]
    span = np.ptp(np.float64([c[t][1:] for t in ts]), 0)
    votes = []
    for t in [ts[i] for i in np.unique(np.linspace(1, len(ts) - 2, 8).astype(int))]:
        b = [v / k for v in c[t][1:]]
        for i in np.flatnonzero(span > .5 * span.max()):
            lim = (w, h)[i % 2]
            if not 6 < b[i] < lim - 7:
                continue
            lo, hi = (b[1], b[3]) if i % 2 == 0 else (b[0], b[2])
            lo, hi = max(0, int(lo) + 3), min((h, w)[i % 2], int(hi) - 3)
            if hi - lo < 12:
                continue
            q, _ = seam(V, [t], "x" if i % 2 == 0 else "y", int(round(b[i])), lo, hi, 4)
            on = runs_across(V, [t], "x" if i % 2 == 0 else "y", int(round(b[i])), lo, hi)
            votes.append(q > 2.6 or q > 1.6 and (on is None or on < .5))
    return len(votes) >= 2 and np.mean(votes) > .6


def _even(small, c, ts):
    out = []
    for t in ts[::3]:
        x0, y0, x1, y1 = c[t][1:]
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * .6
        p = flat(small[t])[max(0, int(cy - r)):max(1, int(cy + r)), max(0, int(cx - r)):max(1, int(cx + r))]
        out.append(p.std() if p.size else 0)
    return np.median(out) < 7


def _widen(small, c):
    """A window that reaches the edge of the frame is easily cut short by a line inside its picture. Where its borders run on to the edge, so does the window."""
    ts = sorted(c)
    pick = [ts[i] for i in np.unique(np.linspace(0, len(ts) - 1, 9).astype(int))]
    h, w = small[ts[0]].shape[:2]
    out = {t: list(b) for t, b in c.items()}
    for i in range(4):  # left, top, right, bottom of (support, x0, y0, x1, y1)
        lim = (w, h)[i % 2]
        votes = []
        for t in pick:
            I, b = small[t].astype(np.int16), [int(round(v)) for v in out[t][1:]]
            lo, hi = (0, b[i]) if i < 2 else (b[i], lim)
            if hi - lo < 5:
                continue
            for j in ((1, 3) if i % 2 == 0 else (0, 2)):
                p = b[j]
                if not 2 < p < (w, h)[j % 2] - 3:
                    continue
                d = max((float((np.abs(I[p + e + 1, lo:hi] - I[p + e - 1, lo:hi]).max(-1) > 10).mean()) if i % 2 == 0 else float((np.abs(I[lo:hi, p + e + 1] - I[lo:hi, p + e - 1]).max(-1) > 10).mean())) for e in (-1, 0, 1))
                votes.append(d)
        if len(votes) >= 3 and np.median(votes) > .5:
            for t in out:
                out[t][i + 1] = 0 if i < 2 else lim - 1
    return {t: tuple(b) for t, b in out.items()}


def _extend(small, c, shape, need=.55, cuts=()):
    """Follow a window past the first and last frame on which it was plain to see: until it has left, or its border is no longer there."""
    c, all_ = dict(c), sorted(small)
    for way in (1, -1):
        misses = 0
        ts = sorted(c)
        spots = [t for t in (all_ if way > 0 else all_[::-1]) if (t - ts[-1] if way > 0 else ts[0] - t) > 0]
        for t in spots:
            known = sorted(c, reverse=way > 0)
            last = np.float64(c[known[0]][1:])
            if abs(t - known[0]) > 4 or bisect.bisect_right(cuts, t) != bisect.bisect_right(cuts, known[0]):
                break
            v = (last - np.float64(c[known[2]][1:])) / (known[0] - known[2]) if len(known) > 2 else np.zeros(4)
            got = _refit(small[t], last + v * (t - known[0]), shape)
            if got is None or got[0] < need:
                misses += 1
                if misses > 2:
                    break
                continue
            misses = 0
            c[t] = got
    return c


def _refit(f, box, shape, reach=5):
    """The border nearest to where it is expected on one frame: (support, box)."""
    h, w = f.shape[:2]
    I = f.astype(np.int16)
    if shape == "ellipse":
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        cx, cy, r = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, (box[2] - box[0]) / 2
        best = (0, None)
        for dx in range(-4, 5, 2):
            for dy in range(-4, 5, 2):
                for dr in (-3, -2, -1, 0, 1, 2, 3):
                    q = r + dr
                    if q < 3:
                        continue
                    x, y = cx + dx + np.cos(a) * q, cy + dy + np.sin(a) * q
                    seen = (x > 2) & (x < w - 3) & (y > 2) & (y < h - 3)
                    if seen.mean() < .3:
                        continue
                    at = lambda e: (np.clip(np.round(cy + dy + (q + e) * np.sin(a)), 0, h - 1).astype(int), np.clip(np.round(cx + dx + (q + e) * np.cos(a)), 0, w - 1).astype(int))
                    s = float((np.abs(I[at(1.5)] - I[at(-1.5)]).max(1) > 14)[seen].mean())
                    if s > best[0]:
                        best = (s, (cx + dx - q, cy + dy - q, cx + dx + q, cy + dy + q))
        return None if best[1] is None else (best[0], *map(float, best[1]))
    out, support = list(np.clip(box, 0, [w, h, w, h])), []
    if out[2] - out[0] < 4 or out[3] - out[1] < 4:
        return None
    x0, y0, x1, y1 = (int(round(v)) for v in out)
    for i in range(4):
        lim = (w, h)[i % 2]
        if box[i] < 2 or box[i] > lim - 3:
            out[i] = 0.0 if i < 2 else float(lim - 1)
            continue
        best = (0, None)
        for p in range(max(2, int(box[i]) - reach), min(lim - 2, int(box[i]) + reach + 1)):
            d = np.abs(I[y0 + 1:max(y0 + 2, y1 - 1), p + 1] - I[y0 + 1:max(y0 + 2, y1 - 1), p - 1]) if i % 2 == 0 else np.abs(I[p + 1, x0 + 1:max(x0 + 2, x1 - 1)] - I[p - 1, x0 + 1:max(x0 + 2, x1 - 1)])
            s = float((d.max(-1) > 14).mean()) - .004 * abs(p - box[i])
            if s > best[0]:
                best = (s, p)
        if best[1] is None:
            return None
        out[i] = float(best[1])
        support.append(best[0])
    return (min(support), *map(float, out)) if support else None


def _finer(f, box, shape):
    """Settle a box found on a small picture onto the exact borders at this size."""
    h, w = f.shape[:2]
    if shape == "ellipse":
        return [float(v) for v in box]
    I, out = f.astype(np.int16), list(box)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    for i in range(4):
        limit = w if i % 2 == 0 else h
        c = int(round(box[i]))
        if c < 4:
            out[i] = 0.0
            continue
        if c > limit - 5:
            out[i] = float(limit)
            continue
        def step(p):
            a, b = max(p - 1, 0), min(p, limit - 1)
            d = np.abs(I[max(0, y0 + 3):max(1, y1 - 3), b] - I[max(0, y0 + 3):max(1, y1 - 3), a]) if i % 2 == 0 else np.abs(I[b, max(0, x0 + 3):max(1, x1 - 3)] - I[a, max(0, x0 + 3):max(1, x1 - 3)])
            return float(np.minimum(d.max(-1), 40).mean()) if d.size else 0.0
        spots = range(max(1, c - 4), min(limit, c + 5))
        s = np.array([step(p) for p in spots])
        j = int(s.argmax())
        near = slice(max(0, j - 1), j + 2)
        base = np.maximum(s[near] - np.median(s), 0)
        out[i] = float((np.arange(spots.start, spots.stop)[near] * base).sum() / base.sum()) if base.sum() > 1e-6 else float(spots[j])
    return out
