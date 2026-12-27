"""Proof that a recipe is right: rebuild the reference from its own pictures, using only the recipe, and compare.

Every frame is rebuilt without looking at that frame. The recipe says which source shows where; each source's picture is recovered from the OTHER frames that show it,
carried to where the recipe says it is now, and the result is compared with what is really there. A missed cut, window, border, colour change or move leaves an error
exactly where and when it happens. What no other frame shows is counted as unknown, never as right.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import compose, layout, scene

GOOD = 14.0  # a block within this many levels (of 255) counts as rebuilt


class Trace:
    """Where every source of a recipe is on one frame: a map of which layer shows at each pixel, and each layer's matrix."""

    def __init__(self, plan, size, t):
        self.t, self.size = t, size
        W, H = size
        self.who = np.zeros((H, W), np.int16)  # 0 nothing, -1 drawn by the recipe itself, k = layers[k-1]
        self.layers = []  # (slot, source position, matrix from the unit square to the screen, filters)
        self.drawn = False
        self._walk(plan, plan["scene"], t, np.eye(3), size, None, [], ())

    def _cover(self, poly, seen):
        W, H = self.size
        x0, y0, x1, y1 = compose.bounds(poly)
        area = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        m = np.zeros((H, W), bool)
        if area[2] > area[0] and area[3] > area[1]:
            c = compose.cover(poly, area)
            m[area[1]:area[3], area[0]:area[2]] = True if c is None else c > .5
        return m if seen is None else m & seen

    def _walk(self, plan, nodes, t, M, box, seen, looks, trail):
        for i, n in enumerate(nodes):
            u = scene.alive(n, t)
            if u is None:
                continue
            strength = scene.at(n.get("opacity"), u, 1)
            if strength <= .02:
                continue
            m, own = scene.place(n, u, box)
            m = M @ m
            shown = self._cover(compose.project(m, compose.corners(own)), seen) if not (n["kind"] in ("group", "use") and not n.get("clip", True)) else seen
            k = n.get("mask") or {}
            if "node" in k:
                sheet = compose.Patch(0, 0, *self.size)
                v = scene.alive(k["node"], u)
                if v is not None:
                    compose.Painter({**plan, "output": {"width": self.size[0], "height": self.size[1]}}, _Blank()).layer(k["node"], v, m, own, sheet, [])
                a = sheet.data[..., 3] > .5
                shown = (~a if k.get("invert") else a) & (True if shown is None else shown)
            f = [(q, u - q["span"][0] if "span" in q else u) for q in n.get("filters", ()) if "span" not in q or q["span"][0] <= u < q["span"][1]]
            if n["kind"] == "media":
                pos = scene.at(n.get("time"), u, u)
                self.layers.append((n["slot"], pos, m @ np.diag([own[0], own[1], 1.0]), f + looks, strength, n.get("blend", "normal")))
                self.who[shown] = len(self.layers) if strength >= 1 and n.get("blend", "normal") == "normal" else -2  # a mixture is nobody's clean picture
                self.drawn |= strength < 1 or n.get("blend", "normal") != "normal"
            elif n["kind"] in ("group", "use"):
                self._walk(plan, n["children"] if n["kind"] == "group" else plan["parts"][n["part"]], scene.inner_time(n, u), m, own, shown, f + looks, (*trail, i))
            elif "person" not in k:
                self.who[shown] = -1


class _Blank:
    def picture(self, slot, pos):
        return np.full((8, 8, 3), 128, np.uint8), None, None

    def person(self, slot, pos):
        return np.full((8, 8), 255, np.uint8), None

    def focus(self, slot):
        return .5, .5

    def see_through(self, slot):
        return False


def _warp(img, T, size, how=cv2.INTER_LINEAR, edge=cv2.BORDER_CONSTANT):
    C, D = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1.0]]), np.array([[1, 0, -.5], [0, 1, -.5], [0, 0, 1.0]])
    T = D @ T @ C
    k = np.sqrt(abs(np.linalg.det(T[:2, :2] / T[2, 2])))
    if k < .75:  # shrink with averaging first
        s = max(k, .02)
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / img.shape[1], small.shape[0] / img.shape[0]
        S = np.array([[1 / fx, 0, .5 / fx - .5], [0, 1 / fy, .5 / fy - .5], [0, 0, 1.0]])
        img, T = small, T @ S
    if abs(T[2, 0]) < 1e-9 and abs(T[2, 1]) < 1e-9:
        return cv2.warpAffine(img, T[:2] / T[2, 2], size, flags=how, borderMode=edge)
    return cv2.warpPerspective(img, T, size, flags=how, borderMode=edge)


def undo(filters):
    """Can the look of these filters be taken off again? Only plain colour changes can. A softened picture is compared with itself, equally soft."""
    return all(f["type"] in ("matrix", "blur") for f, _ in filters)


def _kin(layer):
    """What a layer's picture may be rebuilt from: the same footage, as soft as it is."""
    return layer[0], *(str(f.get("by")) for f, _ in layer[3] if f["type"] == "blur")


def _matrices(filters):
    M = np.eye(4)
    for f, u in filters:
        if f["type"] != "matrix":
            continue
        m = np.eye(4)
        m[:3] = np.float64(scene.at(f["m"], u)).reshape(3, 4)
        M = m @ M
    return M


def _between(A, B, va, vb, share):
    """The picture between two neighbours of a moving shot, following movement from both sides. Falls back on whichever side can see."""
    ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
    if not (va & vb).any() or cv2.absdiff(ga, gb)[va & vb].mean() < 1.2:
        return np.where(va[..., None], A, B), va | vb
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    # Outside what a neighbour can see, borrow the other one, so that flow is not drawn to false edges.
    fa, fb = np.where(va, ga, gb).astype(np.uint8), np.where(vb, gb, ga).astype(np.uint8)
    f, g = dis.calc(fa, fb, None), dis.calc(fb, fa, None)
    h, w = ga.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pull = lambda img, fl, k, how=cv2.INTER_LINEAR: cv2.remap(img, xs + fl[..., 0] * np.float32(k), ys + fl[..., 1] * np.float32(k), how, borderMode=cv2.BORDER_REPLICATE)
    a, b = pull(A, g, share), pull(B, f, 1 - share)
    sa, sb = pull(va.astype(np.uint8), g, share, cv2.INTER_NEAREST) > 0, pull(vb.astype(np.uint8), f, 1 - share, cv2.INTER_NEAREST) > 0
    out = np.where((sa & sb)[..., None], a.astype(np.float32) * (1 - share) + b.astype(np.float32) * share, np.where(sa[..., None], a, b))
    return out.astype(np.uint8), sa | sb


def twins(V):
    """Number the runs of frames that merely repeat each other. A held frame must not be rebuilt from its own copy."""
    run = np.zeros(len(V), int)
    for t in range(1, len(V)):
        d = cv2.absdiff(V[t], V[t - 1])
        run[t] = run[t - 1] + (d.mean() >= .35 or np.count_nonzero(d > 8) >= .005 * d.size)
    return run


def frame(V, traces, t, by_slot, run):
    """Rebuild frame t from the others. Returns (picture, which pixels are known)."""
    W, H = traces[t].size
    out, known = np.zeros((H, W, 3), np.float32), np.zeros((H, W), bool)
    now = traces[t]

    def recover(i, area=None):
        """The picture of one layer, seen in other frames: all of it, or only the part of the screen in `area`."""
        slot, pos, T, looks, strength, blend = now.layers[i]
        x0, y0, x1, y1 = area or (0, 0, W, H)
        mine = (now.who == i + 1)[y0:y1, x0:x1]
        crop, size_ = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]), (x1 - x0, y1 - y0)
        found = []
        size = lambda T: abs(np.linalg.det(T[:2, :2])) ** .5
        fine = size(T)
        # A small copy of a picture says little about a large one, so sharp sightings go first.
        order = sorted((abs(p - pos) + 3 * max(0, np.log2(fine / max(size(traces[q].layers[j][2]), 1e-6)) - .15) + .001 * abs(q - t), q, j) for q, j, p in by_slot[_kin(now.layers[i])] if run[q] != run[t])
        before = [(d, q, j) for d, q, j in order if traces[q].layers[j][1] <= pos + 1e-6]
        after = [(d, q, j) for d, q, j in order if traces[q].layers[j][1] > pos + 1e-6]
        d_still = lambda side: len({traces[q].layers[j][1] for _, q, j in side[:24]}) == 1
        for side in (before, after):
            got, seen = None, None
            for d, q, j in side[:24 if d_still(side) else 3]:
                if d > 8 or not undo(traces[q].layers[j][3]) or got is not None and mine.any() and seen[mine].mean() > .995:
                    break
                _, p, T2, looks2, s2, b2 = traces[q].layers[j]
                if s2 < 1 or abs(np.linalg.det(T2)) < 1e-9:
                    continue
                back = crop @ T @ np.linalg.inv(T2)
                img = _warp(V[q], back, size_, edge=cv2.BORDER_REPLICATE)
                see = _warp((traces[q].who == j + 1).astype(np.uint8) * 255, back, size_) > 250
                if looks2 or looks:
                    if not undo(looks):
                        return None
                    C = _matrices(looks) @ np.linalg.inv(_matrices(looks2) + 1e-6 * np.eye(4))
                    img = np.clip((img[..., ::-1].astype(np.float32) @ C[:3, :3].T.astype(np.float32) + 255 * C[:3, 3].astype(np.float32))[..., ::-1], 0, 255).astype(np.uint8)
                if got is None:
                    got, seen, first = img, see, d
                else:
                    more = see & ~seen
                    got = np.where(more[..., None], img, got)
                    seen = seen | see
            if got is not None:
                found.append((got, seen, first))
        if not found:
            return None
        if len(found) == 1:
            return found[0][:2]
        (A, va, da), (B, vb, db) = found
        if da < .01:
            return np.where(va[..., None], A, B), va | vb
        return _between(A, B, va, vb, da / max(da + db, 1e-6))
    if now.drawn:  # blends are put together from the whole pictures under them
        for i, (slot, pos, T, looks, strength, blend) in enumerate(now.layers):
            got = recover(i)
            if got is None or blend != "normal":
                continue
            box = np.zeros((H, W), bool)
            x0, y0, x1, y1 = compose.bounds(compose.project(T, compose.corners((1, 1))))
            box[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
            ok = got[1] & box
            out[ok] = out[ok] * (1 - strength) + got[0][ok] * strength
            known = np.where(ok, known | (strength > .98) | known, known & ~box if strength > .1 else known)
        return out.astype(np.uint8), known
    for i in range(len(now.layers)):
        mine = now.who == i + 1
        if not mine.any():
            continue
        ys, xs = np.flatnonzero(mine.any(1)), np.flatnonzero(mine.any(0))
        area = max(0, xs[0] - 24), max(0, ys[0] - 24), min(W, xs[-1] + 25), min(H, ys[-1] + 25)
        if min(area[2] - area[0], area[3] - area[1]) < 24:
            area = None
        got = recover(i, area)
        if got is None:
            continue
        here = (slice(area[1], area[3]), slice(area[0], area[2])) if area else (slice(None), slice(None))
        ok = mine[here] & got[1]
        out[here][ok] = got[0][ok]
        known[here] |= ok
    return out.astype(np.uint8), known


def compare(V, plan, masks=None, drawn=None, every=1, keep=()):
    """Score a recipe against the reference's frames (at any size). `drawn` marks areas the recipe paints itself, such as lettering: {box shares: span}.

    Returns the report, plus the rebuilt frames asked for in `keep`.
    """
    n, H, W = V.shape[:3]
    size = (W, H)
    small = {**plan, "output": {**plan["output"], "width": W, "height": H}}
    with ThreadPoolExecutor(4) as pool:
        traces = list(pool.map(lambda t: Trace(small, size, t), range(n)))
        by_slot = {}
        for t, tr in enumerate(traces):
            for j, layer in enumerate(tr.layers):
                by_slot.setdefault(_kin(layer), []).append((t, j, layer[1]))
        run = twins(V)
        rows, cols = max(1, round(H / 15)), max(1, round(W / 15))
        kept = {}

        def one(t):
            got, known = frame(V, traces, t, by_slot, run)
            solid = traces[t].who <= 0 if not traces[t].drawn else traces[t].who == -1
            if solid.any():  # flat colours and shapes are drawn as the recipe says
                img = compose.Painter(small, _Blank()).frame(t)
                got[solid], known = img[solid], known | solid
            d = np.abs(cv2.GaussianBlur(got, (3, 3), 0).astype(np.int16) - cv2.GaussianBlur(V[t], (3, 3), 0)).astype(np.float32) @ np.float32([.114, .587, .299])
            skip = (traces[t].who == 0) & (V[t].max(2) < 24)  # empty surround proves nothing
            for m in (masks or {}).values():
                if t in m:
                    skip |= cv2.dilate(m[t].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            for box, span in drawn or ():
                if span[0] <= t < span[1]:
                    x, y, w, h = box
                    skip[max(0, int(y * H) - 2):int((y + h) * H) + 3, max(0, int(x * W) - 2):int((x + w) * W) + 3] = True
            use = known & ~skip
            share = cv2.resize(use.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
            err = cv2.resize(np.where(use, d, 0), (cols, rows), interpolation=cv2.INTER_AREA) / np.maximum(share, 1e-6)
            count = cv2.resize((~skip).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
            if t in keep:
                kept[t] = (got, known, d)
            return np.where(share > .3, err, np.nan), count
        at = np.array(sorted(keep) if every is None else [t for t in range(n) if t == 0 or run[t] != run[t - 1]][::every])  # a repeated frame is only worth one look
        done = list(pool.map(one, at.tolist()))
    E, C = np.stack([d[0] for d in done]), np.stack([d[1] for d in done])
    # Most of any reel is simply a picture carrying on. The moments something jumps are what an edit is made of, so they are scored on their own.
    jumps = layout.hard(layout.changes(V)[0]) if n > 1 else np.zeros((n, rows, cols), bool)
    jumps = np.stack([cv2.resize((jumps[t] | jumps[min(t + 1, n - 1)]).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > .5 for t in at])
    active = C > .3
    known = ~np.isnan(E) & active
    good = known & (np.nan_to_num(E, nan=99) < GOOD)
    per = np.array([np.nanmean(np.where(k, e, np.nan)) if k.any() else np.nan for e, k in zip(E, known)])
    moments = jumps & active
    report = {"understood": round(float(good.sum() / max(active.sum(), 1)), 4), "changes_understood": round(float((good & moments).sum() / max(moments.sum(), 1)), 4) if moments.sum() > 20 else None,
              "changes_seen_elsewhere": round(float((known & moments).sum() / max(moments.sum(), 1)), 4) if moments.sum() > 20 else None, "seen_elsewhere": round(float(known.sum() / max(active.sum(), 1)), 4),
              "right_where_seen": round(float(good.sum() / max(known.sum(), 1)), 4), "average_error": round(float(np.nanmean(E[known])) if known.any() else 0, 2),
              "worst_frames_error": round(float(np.nanpercentile(per, 95)) if known.any() else 0, 2), "frames": int(n)}
    report["worst"] = worst(E, known, at, H, W)
    return report, kept, (E, known, at)


def layered(V, plan, windows):
    """Measured windows that the recipe does not treat as a layer of their own. windows: [(frame, box in shares, what it is)]."""
    H, W = V.shape[1:3]
    small = {**plan, "output": {**plan["output"], "width": W, "height": H}}
    missed, seen = [], {}
    for t, box, what in windows:
        tr = seen.setdefault(t, Trace(small, (W, H), t))
        x0, y0, x1, y1 = box[0] * W, box[1] * H, (box[0] + box[2]) * W, (box[1] + box[3]) * H
        votes, d = [], max(3, .012 * max(W, H))
        for u in np.linspace(.15, .85, 8):
            for (ix, iy), (ox, oy) in (((x0 + d, y0 + u * (y1 - y0)), (x0 - d, y0 + u * (y1 - y0))), ((x1 - d, y0 + u * (y1 - y0)), (x1 + d, y0 + u * (y1 - y0))),
                                       ((x0 + u * (x1 - x0), y0 + d), (x0 + u * (x1 - x0), y0 - d)), ((x0 + u * (x1 - x0), y1 - d), (x0 + u * (x1 - x0), y1 + d))):
                if 0 <= ox < W and 0 <= oy < H and 0 <= ix < W and 0 <= iy < H:
                    votes.append(tr.who[int(iy), int(ix)] != tr.who[int(oy), int(ox)])
        if votes and np.mean(votes) < .6:
            missed.append({"frame": int(t), "box": [round(float(v), 3) for v in box], "what": what})
    return missed


def worst(E, known, at, H, W, most=10):
    """The places and moments the recipe explains least, as (frames, box in shares, error)."""
    bad = (np.nan_to_num(E, nan=0) > GOOD) & known
    out = []
    rows, cols = E.shape[1:]
    left = bad.copy()
    for _ in range(most):
        score = left.sum((1, 2))
        if score.max() < max(3, .004 * rows * cols):
            break
        t = int(score.argmax())
        a, b = t, t + 1
        while a > 0 and (left[a - 1] & left[t]).sum() > .5 * score[t]:
            a -= 1
        while b < len(left) and (left[b] & left[t]).sum() > .5 * score[t]:
            b += 1
        ys, xs = np.nonzero(left[t])
        box = [xs.min() / cols, ys.min() / rows, (xs.max() + 1 - xs.min()) / cols, (ys.max() + 1 - ys.min()) / rows]
        out.append({"frames": [int(at[a]), int(at[b - 1]) + 1], "box": [round(float(v), 3) for v in box], "error": round(float(E[t][left[t]].mean()), 1), "share": round(float(score[t] / (rows * cols)), 3)})
        left[a:b] = False
    return out


def sheet(V, kept, path):
    """Reference, rebuild and error side by side for the frames kept."""
    rows = []
    for t in sorted(kept):
        got, known, d = kept[t]
        show = got.copy()
        show[~known] = (90, 0, 90)
        heat = cv2.applyColorMap(np.clip(d * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~known] = (90, 0, 90)
        row = np.hstack([V[t], show, heat])
        k = 960 / row.shape[1]
        row = cv2.resize(row, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.putText(row, f"frame {t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(row, f"frame {t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    if rows:
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(path) if rows else None
