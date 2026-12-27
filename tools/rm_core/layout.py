"""Find the windows of an edit: which parts of the picture change on their own, which move, and which hold a picture inside a picture.

Nothing here knows any named style. It measures three things and draws conclusions from them:
  hard change   parts of the picture that a frame ago were somewhere else entirely, even after following movement
  seams         straight borders where the picture on one side does not continue on the other
  camera        how the whole picture shifts, turns and scales from one frame to the next
"""
import bisect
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


def blends(V, most=26):
    """Stretches in which one picture turns gradually into another: [(last clean frame of the first, first clean frame of the second, share of the second per frame)]."""
    n = len(V)
    T = np.stack([cv2.resize(f, (32, 32), interpolation=cv2.INTER_AREA) for f in V]).astype(np.float32).reshape(n, -1)
    found = []
    for d in range(3, most + 1):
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
    keep = []
    for _, a, b, mix in sorted(found):
        if all(b <= q[0] or a >= q[1] for q in keep):
            keep.append((a, b, mix))
    return sorted(keep)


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
                if (share[t] > .5 or t in cuts) and t > at[-1]:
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
                    if k < 1.75 and (dist > 5 or twins) or twins and k < 2.6:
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
    if not likely[1:].any():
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
        if big and .1 < k < .95 and inside and abs(turn_of(M)) < 3 and spread > .15 * min(h, w):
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


def rectangles(f, least=.1, need=.8, most=10):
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
    for cx, cy, r in got[0][:14]:
        best = (0, None)
        for dr in (-2, -1, 0, 1, 2):
            p = lambda q: (np.clip(np.round(cy + q * np.sin(a)), 0, h - 1).astype(int), np.clip(np.round(cx + q * np.cos(a)), 0, w - 1).astype(int))
            seen = (cx + r * np.cos(a) > 1) & (cx + r * np.cos(a) < w - 2) & (cy + r * np.sin(a) > 1) & (cy + r * np.sin(a) < h - 2)
            if seen.mean() < .4:
                continue
            s = float((np.abs(I[p(r + dr + 1.5)] - I[p(r + dr - 1.5)]).max(1) > 16)[seen].mean())
            best = max(best, (s, r + dr), key=lambda x: x[0])
        if best[0] > need:
            r = best[1]
            out.append((best[0], float(cx - r), float(cy - r), float(cx + r), float(cy + r)))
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


def movers(V, held, quiet, least=6):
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
        for c in chains([(t, find(f) if t in near else []) for t, f in small.items()], .035 * max(size)):
            ts = sorted(c)
            if len(ts) < least:
                continue
            B = np.float64([c[t][1:] for t in ts])
            travel = np.ptp(B, 0).max() / max(size)
            if travel < .04:
                continue
            rough = np.abs(np.diff(B, 2, axis=0)).max(1) if len(B) > 2 else np.zeros(1)
            if np.median(rough) > .012 * max(size):
                continue
            proof = []
            for a, b in zip(ts, ts[1:]):
                if b not in grey or a not in grey or np.abs(np.subtract(c[a][1:], c[b][1:])).max() < 1:
                    continue
                proof.append(_apart(grey[a], grey[b], c[a][1:], c[b][1:], shape))
            proof = [p for p in proof if p is not None]
            if len(proof) < 3 or np.mean(proof) < .6:
                continue
            out.append({"shape": shape, "start": ts[0], "end": ts[-1] + 1, "support": float(np.mean([c[t][0] for t in ts])), "proof": float(np.mean(proof)),
                        "path": {t: _finer(V[t], [v / k for v in c[t][1:]], shape) for t in ts}})
    out.sort(key=lambda m: -(m["support"] * len(m["path"]) ** .5 * m["proof"]))
    keep = []
    for m in out:
        same = lambda q: [np.abs(np.subtract(m["path"][t], q["path"][t])).max() for t in m["path"] if t in q["path"]]
        clash = lambda q: any(sum(abs(m["path"][t][i] - q["path"][t][i]) < .02 * w for i in range(4)) >= 2 for t in m["path"] if t in q["path"])
        if all(not same(q) or not clash(q) for q in keep):
            keep.append(m)
        if len(keep) >= 6:
            break
    return keep


def _apart(ga, gb, a, b, shape):
    """1 when the border moved but the picture just inside or just outside it did not go along."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    fl = dis.calc(ga, gb, None)
    h, w = ga.shape
    moved, votes = np.subtract(b, a), []
    for side in range(4):
        if abs(moved[side]) < .8 or a[side] < 3 or a[side] > (w if side % 2 == 0 else h) - 4:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in a)
        for sign in (-1, 1):
            i = int(round(a[side])) + sign * 6
            if side % 2 == 0:
                strip = fl[max(0, y0 + 4):min(h, y1 - 4), min(max(i - 2, 0), w - 1):max(1, min(i + 3, w)), 0]
            else:
                strip = fl[min(max(i - 2, 0), h - 1):max(1, min(i + 3, h)), max(0, x0 + 4):min(w, x1 - 4), 1]
            if strip.size:
                votes.append(abs(float(np.median(strip)) - moved[side]) > .5 * abs(moved[side]))
    return None if not votes else float(any(votes))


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
