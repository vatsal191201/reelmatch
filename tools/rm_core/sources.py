"""Pictures for the layers of a recipe.

`Footage` reads the user's clips. Each clip is decoded once, before drawing starts, at the size it is needed and no larger, into a file of separate pictures.
Slow motion, freezes, reverse and repeats are then only a matter of which picture is asked for, and nine clips on screen need no more memory than one.
"""
import collections
import math
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import cli, media, scene, vision
from .compose import Small, scale_of

STILLS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class Store:
    """Pictures in one file on disk, close to lossless, any of them readable at any time."""

    def __init__(self, path):
        self.path, self.at = Path(path), {}
        self.f = open(path, "wb+")
        self.end, self.lock = 0, threading.Lock()

    def add(self, i, img):
        kind = (".png", []) if img.ndim == 2 else (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        data = cv2.imencode(kind[0], img, kind[1])[1].tobytes()
        self.f.seek(self.end)
        self.f.write(data)
        self.at[i] = (self.end, len(data))
        self.end += len(data)

    def get(self, i):
        a, n = self.at[i]
        with self.lock:
            self.f.flush()
            self.f.seek(a)
            data = self.f.read(n)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

    def close(self):
        self.f.close()
        self.path.unlink(missing_ok=True)


class Pictures:
    """Sources held in memory: slot -> list of pictures. For tests, previews and rebuilding a reference."""

    def __init__(self, slots, people=None, alphas=None):
        self.slots, self.people, self.alphas = slots, people or {}, alphas or {}

    def _index(self, slot, pos):
        return min(max(int(math.floor(pos + .5)), 0), len(self.slots[slot]) - 1)

    def picture(self, slot, pos):
        i = self._index(slot, pos)
        a = self.alphas.get(slot)
        return self.slots[slot][i], a[min(i, len(a) - 1)] if a else None, (slot, i)

    def person(self, slot, pos):
        p = self.people[slot]
        i = min(self._index(slot, pos), len(p) - 1)
        return p[i], ("person", slot, i)

    def focus(self, slot):
        return .5, .5

    def see_through(self, slot):
        return bool(self.alphas.get(slot))


def survey(plan):
    """For every slot: which positions are asked for, how large it is ever drawn, its shape on screen, and where people are needed. Positions are frames of the edit at normal speed."""
    W, H = plan["output"]["width"], plan["output"]["height"]
    seen = {}

    def look(n, u, m, own):
        for slot, person in {(n.get("slot"), False), ((n.get("mask") or {}).get("person"), True)}:
            if not slot:
                continue
            s = seen.setdefault(slot, {"at": set(), "people": set(), "size": 0.0, "shapes": set(), "plain": True, "first": None, "share": collections.Counter()})
            pos = scene.at(n.get("time"), u, u)
            if person:
                pos = scene.at(n["mask"].get("at"), u, pos if n.get("slot") == slot else u)
                s["people"].add(pos)
            s["at"].add(pos)
            if s["first"] is None:
                s["first"] = look.t
            k = scale_of(m, own)
            s["size"] = max(s["size"], own[1] * k)
            if min(own) * k >= 4:  # a picture shrunk to a speck has no shape worth cutting to
                s["shapes"].add(max(.02, round(own[0] / own[1], 2)))
            s["plain"] &= n.get("fit", "cover") == "cover" and "focus" not in n
            if not person:
                w = min(own[0] * k, W) * min(own[1] * k, H) / (W * H)
                s["share"][look.t] = max(s["share"][look.t], min(1.0, w))
    for t in range(plan["frames"]):
        look.t = t
        scene.visit(plan, t, (W, H), look)
    for slot, s in seen.items():
        s["shapes"] = s["shapes"] or {plan["slots"][slot].get("shape") or W / H}
    return seen


class Footage:
    """The user's clips, prepared for one plan inside `workdir`."""

    def __init__(self, plan, workdir, look=None, workers=2):
        self.plan, self.dir = plan, Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(media.Fraction(plan["output"]["fps"]))
        self.need = survey(plan)
        self.stores, self.masks, self.rate, self.origin, self.focused = {}, {}, {}, {}, {}
        self.cache, self.warnings = Small(300e6), []
        empty = sorted(s for s in self.need if not (plan["slots"][s].get("clip") or {}).get("path"))
        if empty:
            raise cli.ToolError(f"{len(empty)} places in the edit have no clip yet ({', '.join(empty[:8])})", "Run assemble to fill them.")
        gone = sorted({plan["slots"][s]["clip"]["path"] for s in self.need if not Path(plan["slots"][s]["clip"]["path"]).exists()})
        if gone:
            raise cli.ToolError(f"Clip is missing: {gone[0]}", "Was the footage moved? Index the folder again.")
        order = sorted(self.need, key=lambda s: self.need[s]["first"])
        with ThreadPoolExecutor(workers) as pool:
            for done, _ in enumerate(pool.map(lambda s: self.prepare(s, look), order), 1):
                if done % 10 == 0 or done == len(order):
                    cli.log(f"  clips ready {done}/{len(order)}")
        for s in order:
            if self.need[s]["people"]:
                self.outline(s)
        vision.release()
        soft = [s for s in order if self.origin[s]["enlarged"] > 1.9]
        if soft:
            self.warnings.append(f"Low-resolution footage is enlarged in {len(soft)} place(s) ({', '.join(soft[:6])}); it may look soft.")

    def prepare(self, slot, look):
        need, clip = self.need[slot], self.plan["slots"][slot]["clip"]
        store = Store(self.dir / f"{slot}.pics")
        still = Path(clip["path"]).suffix.lower() in STILLS
        shape = max(need["shapes"]) if len(need["shapes"]) == 1 or max(need["shapes"]) / min(need["shapes"]) < 1.02 else None
        fx, fy = clip.get("focus_x", .5), clip.get("focus_y", .5)
        if still:
            img = cv2.imread(str(clip["path"]), cv2.IMREAD_COLOR)
            if img is None:
                raise cli.ToolError(f"Cannot read the picture {Path(clip['path']).name}")
            info = {"width": img.shape[1], "height": img.shape[0], "hdr": None}
        else:
            info = media.probe(clip["path"])
        tight = max(1.0, clip.get("crop", 1.0))
        if shape and need["plain"]:  # cut to the shape it is always shown in, once
            fw = min(1.0, shape * info["height"] / info["width"]) / tight
            fh = min(1.0, info["width"] / info["height"] / shape) / tight
            crop = (min(max(fx - fw / 2, 0), 1 - fw), min(max(fy - fh / 2, 0), 1 - fh), fw, fh)
            self.focused[slot] = (.5, .5)
        else:
            crop, self.focused[slot] = (0, 0, 1, 1), (fx, fy)
        cw, ch = info["width"] * crop[2], info["height"] * crop[3]
        widest = max(need["shapes"])
        want = max(need["size"], need["size"] * widest / (cw / ch))  # tall enough that it also covers in width
        k = min(want / ch, 1.6)  # enlarging further only costs time
        w, h = media.even(cw * k), media.even(ch * k)
        speed = clip.get("speed", 1.0)
        spots = sorted(need["at"])
        self.origin[slot] = {"enlarged": want / ch}
        if still:
            x, y = round(crop[0] * img.shape[1]), round(crop[1] * img.shape[0])
            img = cv2.resize(img[y:y + max(1, round(ch)), x:x + max(1, round(cw))], (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            store.add(0, look(slot, img) if look else img)
            self.rate[slot], self.origin[slot]["from"], self.stores[slot] = 0, 0, store
            return
        steps = [b - a for a, b in zip(spots, spots[1:]) if b - a > 1e-3]
        finest = min(steps, default=1.0) * speed
        rate = min(max(1.0, 1 / max(finest, .05)), max(1.0, float(media.Fraction(info["fps"])) / self.fps))  # slow motion uses every frame the clip has
        first, last = min(0.0, spots[0]), spots[-1]
        start = clip["in"] + first * speed / self.fps
        if start < 0:
            first, start = first - start * self.fps / speed, 0.0
        room = max((info["duration"] - start) * self.fps * rate, 1)
        count = min(max(1, round((last - first) * speed * rate) + 1), max(1, math.floor(room)))
        lut = look(slot, info, crop, self.dir) if look else None
        for i, f in enumerate(media.read_frames(info, w, h, media.Fraction(self.plan["output"]["fps"]) * media.Fraction(rate).limit_denominator(8), start=start, count=count, crop=crop, lut=lut, workdir=self.dir)):
            store.add(i, f)
        self.rate[slot], self.origin[slot]["from"], self.stores[slot] = speed * float(media.Fraction(rate).limit_denominator(8)), first, store

    def _index(self, slot, pos):
        return min(max(int(math.floor((pos - self.origin[slot]["from"]) * self.rate[slot] + .5)), 0), len(self.stores[slot].at) - 1)

    def picture(self, slot, pos):
        i = self._index(slot, pos)
        return self.cache.get((slot, i), lambda: self.stores[slot].get(i)), None, (slot, i)

    def person(self, slot, pos):
        i = self._index(slot, pos)
        store = self.masks[slot]
        near = min(store.at, key=lambda j: abs(j - i))
        return self.cache.get(("person", slot, near), lambda: store.get(near)), ("person", slot, near)

    def outline(self, slot):
        """Everyone in the picture as one shape, for every moment a mask of them is needed."""
        store, none = Store(self.dir / f"{slot}.people"), 0
        wanted = sorted({self._index(slot, p) for p in self.need[slot]["people"]})
        before = None
        for i in wanted:
            img = self.stores[slot].get(i)
            k = min(1, 720 / min(img.shape[:2]))
            small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
            found = [p for p in vision.people(small) if p["area"] > .004]
            if found:
                keep = [p["mask"] for p in found if p["area"] > .15 * found[0]["area"]]
                m = np.max(keep, 0)
                if before is not None and before.shape == m.shape:
                    m = .75 * m + .25 * before  # outlines flicker a little from frame to frame
                before = m
            else:
                none += 1
                m = before if before is not None else np.zeros(small.shape[:2], np.float32)
            store.add(i, (np.clip(m, 0, 1) * 255).astype(np.uint8))
        if none > .3 * len(wanted):
            self.warnings.append(f"No clear person was found in {Path(self.plan['slots'][slot]['clip']['path']).name}, which needs one for a cut-out.")
        self.masks[slot] = store

    def focus(self, slot):
        return self.focused.get(slot, (.5, .5))

    def see_through(self, slot):
        return False

    def close(self):
        for s in [*self.stores.values(), *self.masks.values()]:
            s.close()
        shutil.rmtree(self.dir, ignore_errors=True)
