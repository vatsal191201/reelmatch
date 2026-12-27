#!/usr/bin/env python3
"""Look through a folder of clips and score every usable moment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from rm_core import cli, footage, media, vision
from rm_core.plan import Project, read_json, write_json


def index_folder(folder, cache=None):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise cli.ToolError(f"No such folder: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in media.VIDEO_EXTS and p.is_file() and not p.name.startswith("."))
    if not files:
        raise cli.ToolError(f"No video files in {folder}", "Photos are not supported, only video.")
    old = {c["path"]: c for c in (cache or {}).get("clips", [])}
    skipped = []

    def one(p):
        stamp = [p.stat().st_size, int(p.stat().st_mtime)]
        known = old.get(str(p.resolve()))
        if known and known["stamp"] == stamp and all("cut" in s for s in known.get("seen", [{}])):
            return known
        try:
            info = media.probe(p)
            if info["duration"] < .4:
                raise cli.ToolError("shorter than 0.4 seconds")
            tracks, content = footage.measure(info)
            clip = {**info, "stamp": stamp, "tracks": tracks, **content}
        except cli.ToolError as e:
            skipped.append({"file": p.name, "why": str(e)})
            return None
        clip["moments"] = footage.candidates(clip)
        cli.log(f"  {p.name}: {info['duration']:.1f}s")
        return clip
    with ThreadPoolExecutor(2) as pool:
        clips = [c for c in pool.map(one, files) if c]
    if not clips:
        raise cli.ToolError("None of those files could be read", str(skipped))
    vision.release()
    return {"schema": 2, "folder": str(folder.resolve()), "clips": clips}, skipped


def leave_out(clips, wishes):
    """Mark clips, or parts of them, that must never be used: "NAME" or "NAME:3-7.5" (seconds)."""
    for wish in wishes:
        name, _, part = wish.partition(":")
        mine = [c for c in clips if name.lower() in c["name"].lower()]
        if not mine:
            raise cli.ToolError(f"No clip called {name!r}")
        try:
            a, b = (float(v) for v in part.split("-")) if part else (0.0, 1e6)
        except ValueError:
            raise cli.ToolError(f"Could not read {wish!r}", "Write NAME, or NAME:3-7.5 for seconds 3 to 7.5.")
        for c in mine:
            c.setdefault("leave_out", []).append([a, b])


def sheets(clips, out):
    """One labelled thumbnail per moment, best first within each clip."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("moments_*.jpg"):
        old.unlink()
    cells = []
    for i, c in enumerate(clips, 1):
        for m in c["moments"][:4]:
            k = 240 / max(c["width"], c["height"])
            f = next(media.read_frames(c, media.even(c["width"] * k), media.even(c["height"] * k), 10, start=m["in"] + m["length"] / 2, count=1))
            cell = np.full((290, 250, 3), 24, np.uint8)
            y, x = (240 - f.shape[0]) // 2, (250 - f.shape[1]) // 2
            cell[y:y + f.shape[0], x:x + f.shape[1]] = f
            for row, words in enumerate((c["name"][:30], f"at {m['in']:.1f}s  quality {m['quality']:.2f}")):
                cv2.putText(cell, words, (6, 258 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(cell)
    files = []
    for k in range(0, len(cells), 24):
        page = cells[k:k + 24]
        page += [np.full_like(cells[0], 24)] * (-len(page) % 6)
        p = out / f"moments_{k // 24 + 1}.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(page[i:i + 6]) for i in range(0, len(page), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        files.append(str(p))
    return files


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("folder", help="folder with your clips (subfolders included)")
    ap.add_argument("--project", required=True)
    ap.add_argument("--leave-out", nargs="+", default=[], metavar="NAME[:A-B]", help="clips, or seconds A to B of a clip, that must never be used")
    a = ap.parse_args()
    project = Project(a.project, create=True)
    index, skipped = index_folder(a.folder, read_json(project.index) if project.index.exists() else None)
    clips = index["clips"]
    leave_out(clips, a.leave_out)
    write_json(project.index, index)
    return {"project": project.name, "clips": [
        {"file": c["name"], "seconds": round(c["duration"], 1), "size": f"{c['width']}x{c['height']}", "fps": c["fps_measured"],
         "hdr": c["hdr"], "best_quality": max((m["quality"] for m in c["moments"]), default=0)} for c in clips],
        "total_seconds": round(sum(c["duration"] for c in clips), 1), "skipped": skipped,
        "look_at": sheets(clips, project.dir / "moments"), "next": "Look at the moments, then assemble."}


if __name__ == "__main__":
    cli.main(run)
