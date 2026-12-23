"""Talking-to-camera logic: which words stay. Works on plain word lists, no audio needed."""
import re
from collections import Counter
from difflib import SequenceMatcher

FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "hmm", "mmm", "mm", "ah", "eh"}
DOUBLES = {"very", "really", "no", "yes", "bye", "ha", "so", "many", "that", "had", "never", "go", "now"}  # said twice on purpose
REDO = re.compile(r"\b(let me|lemme|i'll|can i) (just )?(start|do|say|try|redo|go) (that |this |it )?(again|over|from)|\bstart (again|over)\b|"
                  r"\b(one more time|take (two|three|four|\d)|scrap that|cut that|messed (that|it) up|sorry)\b")
STOP = set("a an the and or but so to of in on at for with is are was were be been it its it's this that i you we they he she my your our me "
           "just like do does did have has had not as if then than from by about there here what when how".split())


def norm(word):
    return re.sub(r"[^\w']", "", word.lower())


def to_lines(words, pause=.55):
    """Split words into spoken lines at sentence ends and pauses."""
    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = nxt["start"] - w["end"] if nxt and nxt["file"] == w["file"] else 9
        if gap >= pause or (re.search(r"[.!?]$", w["text"]) and (gap > .2 or len(cur) > 7)):
            lines.append(cur)
            cur = []
    return [{"id": i, "words": l} for i, l in enumerate(lines, 1)]


def clean(words):
    """Drop fillers and stutters ("I want, I want to"). Returns (kept, dropped)."""
    keep = [w for w in words if norm(w["text"]) not in FILLERS and norm(w["text"])]
    gone = [w for w in words if w not in keep]
    again = True
    while again:
        again = False
        for n in range(6, 0, -1):
            for i in range(len(keep) - 2 * n + 1):
                a, b = ([norm(w["text"]) for w in keep[j:j + n]] for j in (i, i + n))
                if a == b and not (n == 1 and a[0] in DOUBLES):
                    gone += keep[i:i + n]  # the second attempt is the one they went on with
                    del keep[i:i + n]
                    again = True
                    break
            if again:
                break
    return keep, gone


def same_line(a, b):
    """True if b is another take of a: nearly the same words, or a is an abandoned start of b."""
    if min(len(a), len(b)) < 2:
        return False
    m = SequenceMatcher(None, a, b, autojunk=False)
    # "Point one covers cost" / "Point two covers time" share a frame but say different things.
    # Losing a real point is worse than keeping a spare take, so one clearly different content
    # word is enough to keep both. Misheard words ("book"/"boop") still look alike.
    for tag, i, j, k, l in m.get_opcodes():
        x, y = ([w for w in side if w not in STOP] for side in (a[i:j], b[k:l]))
        if tag == "replace" and x and y and SequenceMatcher(None, "".join(x), "".join(y)).ratio() < .5:
            return False
    if m.ratio() >= .72:
        return True
    n = min(len(a), len(b))
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    head = SequenceMatcher(None, short, long[:n], autojunk=False).ratio()
    return n >= 3 and head >= .8


def judge(lines, reach=6):
    """Mark each line keep/drop with a reason. The best take of every line survives."""
    for l in lines:
        kept, gone = clean(l["words"])
        l.update(kept=kept, fluffs=len(gone), text=" ".join(w["text"] for w in kept), keep=True, reason="")
        l["key"] = [norm(w["text"]) for w in kept]
        if not kept:
            l.update(keep=False, reason="only filler")
        elif REDO.search(" ".join(l["key"])) and len(l["key"]) <= 9:
            l.update(keep=False, reason="asking for another take")
    group = {}
    live = [l for l in lines if l["keep"]]
    for i, a in enumerate(live):
        for b in live[i + 1:i + 1 + reach]:
            if same_line(a["key"], b["key"]):
                group[b["id"]] = group.setdefault(a["id"], a["id"])
    takes = {}
    for l in live:
        takes.setdefault(group.get(l["id"], l["id"]), []).append(l)
    for some in takes.values():
        longest = max(len(l["key"]) for l in some)
        for k, l in enumerate(some):
            sure = sum(w.get("p", 1) for w in l["kept"]) / len(l["kept"])
            gaps = sum(max(0, b["start"] - a["end"] - .25) for a, b in zip(l["kept"], l["kept"][1:]))
            l["take_score"] = round(.45 * len(l["key"]) / longest + .25 * sure + .15 * (k + 1) / len(some) - .06 * l["fluffs"] - .1 * gaps, 4)
        best = max(some, key=lambda l: l["take_score"])
        for l in some:
            if l is not best:
                l.update(keep=False, reason=f"another take of line {best['id']}")
    return lines


def spans(line, max_pause=.35):
    """Continuous pieces of a kept line: split where words were cut or the pause is long."""
    out = []
    for w in line["kept"]:
        prev = out[-1][-1] if out else None
        joined = prev and w["file"] == prev["file"] and w["i"] == prev["i"] + 1 and w["start"] - prev["end"] <= max_pause
        out[-1].append(w) if joined else out.append([w])
    return out


def seconds(line, pad=.18):
    return sum(s[-1]["end"] - s[0]["start"] + pad for s in spans(line))


def fit(lines, target):
    """Drop the least informative lines until the length fits. Opening and closing lines stay."""
    counts = Counter(k for l in lines if l["keep"] for k in set(l["key"]) if k not in STOP)
    while target:
        live = [l for l in lines if l["keep"]]
        total = sum(map(seconds, live))
        if total <= target * 1.05 or len(live) <= 2:
            break
        def worth(l):
            content = [k for k in l["key"] if k not in STOP]
            return sum(1 / counts[k] for k in content) / max(.8, seconds(l)) + (.5 if any(k.isdigit() for k in content) else 0)
        middle = [l for l in live[1:-1] if total - seconds(l) >= target * .8] or live[1:-1]
        min(middle, key=worth).update(keep=False, reason="cut to fit the length")
    return lines
