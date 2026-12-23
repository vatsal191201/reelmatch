"""Compare two edit timelines: do they cut, flash and write at the same moments?"""


def pair_up(a, b, reach):
    """Match frame numbers of two lists one to one, in order: [(from a, from b or None)], leftovers of b."""
    left, out = list(b), []
    for x in a:
        near = min(left, key=lambda y: abs(y - x), default=None)
        if near is not None and abs(near - x) <= reach:
            left.remove(near)
        else:
            near = None
        out.append((x, near))
    return out, left


def cuts(a, b, reach=4):
    """Cut agreement in frames between two plans."""
    pairs, extra = pair_up([s["start_frame"] for s in a["shots"][1:]], [s["start_frame"] for s in b["shots"][1:]], reach)
    off = [y - x for x, y in pairs if y is not None]
    return {"a": len(pairs), "b": len(b["shots"]) - 1, "matched": len(off), "exact": sum(o == 0 for o in off), "worst_frames_off": max(map(abs, off), default=None),
            "only_in_a": [x for x, y in pairs if y is None], "only_in_b": extra}


def effects(a, b, reach=2):
    """Effect by effect: same kind, starting and ending within `reach` frames. Returns rows, one per effect of either plan."""
    left, rows = list(b.get("effects", [])), []
    for e in a.get("effects", []):
        near = [o for o in left if o["type"] == e["type"] and abs(o["start_frame"] - e["start_frame"]) <= reach]
        # A flash run can be divided differently, so fall back to any overlap of the same kind.
        near = near or [o for o in left if o["type"] == e["type"] and o["start_frame"] < e["end_frame"] and o["end_frame"] > e["start_frame"]]
        o = min(near, key=lambda o: abs(o["start_frame"] - e["start_frame"]) + abs(o["end_frame"] - e["end_frame"]), default=None)
        if o:
            left.remove(o)
        rows.append({"type": e["type"], "a": [e["start_frame"], e["end_frame"]], "b": o and [o["start_frame"], o["end_frame"]],
                     "start_off": o and o["start_frame"] - e["start_frame"], "end_off": o and o["end_frame"] - e["end_frame"]})
    rows += [{"type": o["type"], "a": None, "b": [o["start_frame"], o["end_frame"]], "start_off": None, "end_off": None} for o in left]
    return sorted(rows, key=lambda r: (r["a"] or r["b"]))


def summary(rows):
    """Per kind of effect: how many, matched, exact."""
    out = {}
    for r in rows:
        s = out.setdefault(r["type"], {"in_a": 0, "in_b": 0, "matched": 0, "exact": 0})
        s["in_a"] += r["a"] is not None
        s["in_b"] += r["b"] is not None
        s["matched"] += r["start_off"] is not None
        s["exact"] += r["start_off"] == 0 and r["end_off"] == 0
    return out
