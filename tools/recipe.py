#!/usr/bin/env python3
"""The reference as layers over time: read it, prove it by rebuilding the reference from it, correct it, or keep it as a style."""
import shutil
import time

import cv2
import numpy as np

from rm_core import cli, layers, media, reading, rebuild, scene
from rm_core.plan import Project, fps_of, read_json, write_json


def source(project):
    """The reference's own file when it is still there, otherwise the working copy."""
    pattern = read_json(project.pattern)
    p = (pattern.get("reference") or {}).get("path")
    from pathlib import Path
    proxy = project.reference / "proxy.mp4"
    if p and Path(p).exists():
        return p, pattern
    if not proxy.exists():
        raise cli.ToolError("The reference is no longer in this project", "Analyse it again.")
    return proxy, pattern


def read(project):
    path, pattern = source(project)
    cli.log("Reading how the edit is built...")
    plan, evidence, V = reading.read(path)
    reel = reading.Reel(path)
    w, h = pattern["output"]["width"], pattern["output"]["height"]
    plan.update(schema=3, kind="pattern", output={"width": w, "height": h, "fps": pattern["output"]["fps"], "audio": "none"},
                reference={**pattern["reference"], "frames": plan["frames"]}, beat=pattern.get("beat"), grade={"strength": .7})
    cli.log("  lettering, lines and what each picture shows...")
    unknown = layers.dress(reel, plan, evidence["marks"], pattern["texts"])
    layers.needs(plan, evidence["views"])
    said, layered = layers.style_of(plan, evidence)
    plan["use"] = layered
    plan["evidence"] = {"style": said, "unknown_marks": unknown, "canvas": evidence["canvas"], "notes": evidence["notes"], "windows": evidence["windows"][:400]}
    scene.validate(plan)
    masks = project.reference / "fills"
    shutil.rmtree(masks, ignore_errors=True)
    if evidence["masks"]:
        masks.mkdir()
        for name, by_frame in evidence["masks"].items():
            np.savez_compressed(masks / f"{name}.npz", **{str(t): m for t, m in by_frame.items()})
    write_json(project.recipe, plan)
    return plan


def prove(project, plan, frames=()):
    """Rebuild the reference from the recipe and score it. Every frame is made only from other frames, so a wrong recipe cannot hide."""
    path, _ = source(project)
    reel = reading.Reel(path)
    small = max(240, 480 if plan["frames"] < 900 else 360)
    cli.log("Rebuilding the reference from the recipe...")
    V = reel.part(long=small)
    n, H, W = V.shape[:3]
    if n != plan["frames"]:
        raise cli.ToolError(f"The recipe lasts {plan['frames']} frames and the reference {n}", "They must be equal for a rebuild.")
    masks = {}
    canvas = plan.get("evidence", {}).get("canvas", [0, 0, 1, 1])
    for p in sorted((project.reference / "fills").glob("*.npz")):
        for t, m in np.load(p).items():
            full = np.zeros((H, W), bool)
            x0, y0, x1, y1 = round(canvas[0] * W), round(canvas[1] * H), round((canvas[0] + canvas[2]) * W), round((canvas[1] + canvas[3]) * H)
            full[y0:y1, x0:x1] = cv2.resize(m.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
            masks.setdefault(p.stem, {})[int(t)] = full
    drawn = [(scene.at(q["box"], 0), q.get("span", [0, n])) for q in plan["scene"] if q["kind"] == "text" or str(q.get("id", "")).startswith(("line", "cross", "plate"))]
    drawn += [(m["box"], [m["start"], m["end"]]) for m in plan.get("evidence", {}).get("unknown_marks", [])]
    report, _, _ = rebuild.compare(V, plan, masks, drawn)
    worst = report.pop("worst")
    fps = reel.fps
    missed = rebuild.layered(V, plan, plan.get("evidence", {}).get("windows", []))
    keep = set(frames) or {(q["frames"][0] + q["frames"][1] - 1) // 2 for q in worst[:6]}
    pictures = []
    if keep:
        _, kept, _ = rebuild.compare(V, plan, masks, drawn, every=None, keep=keep)
        folder = project.reference / "rebuild"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        p = rebuild.sheet(V, kept, folder / "worst.jpg")
        pictures = [p] if p else []
    report["worst"] = [{**q, "at": round(q["frames"][0] / fps, 2)} for q in worst]
    report["windows_missing"] = missed[:8]
    plan.setdefault("evidence", {})["rebuild"] = report
    write_json(project.recipe, plan)
    return report, pictures


def look(project, plan, first, last, out, step=1):
    """Frames of the reference side by side, numbered, to see exactly what happens and when."""
    path, _ = source(project)
    reel = reading.Reel(path)
    last = min(last, plan["frames"] - 1)
    at = list(range(first, last + 1, max(step, (last - first) // 48 + 1)))
    k = min(1.0, 300 / max(reel.w, reel.h))
    w, h = media.even(reel.w * k), media.even(reel.h * k)
    cells = {}
    for i, f in enumerate(media.read_frames(reel.info, w, h, reel.info["fps"], start=max(0, first - .25) / reel.fps, count=last - first + 1)):
        if first + i in at:
            f = np.array(f)
            for ink, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(f, str(first + i), (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, ink, thick, cv2.LINE_AA)
            cells[first + i] = cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(60, 60, 60))
    row = list(cells.values())
    per = 4 if w > h else 7
    row += [np.zeros_like(row[0])] * (-len(row) % per)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.hstack(row[i:i + per]) for i in range(0, len(row), per)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return str(out)


def told(project, plan, report, pictures, seconds=None):
    fps = float(fps_of(plan))
    return {"project": project.name, "recipe": str(project.recipe), "made_of_layers": plan["use"], "built_from": plan["evidence"]["style"], "pictures": len(plan["slots"]),
            "seconds": round(plan["frames"] / fps, 2), "rebuild": report, "words": {k: {"reference": w.get("reference"), "from": round(w["start"] / fps, 2), "to": round(w["end"] / fps, 2)} for k, w in plan["words"].items()},
            "unread_signs": plan["evidence"]["unknown_marks"][:12], "look_at": pictures, **({"took_seconds": round(seconds, 1)} if seconds else {}),
            "next": ("Open look_at (reference, rebuild, difference). Correct recipe.json where the rebuild is wrong and run --rebuild again; see docs/recipes.md. Then index the clips."
                     if plan["use"] else "This is an ordinary run of shots: assemble will use the shot pattern. If you can see split screens, windows, cards or cut-outs, it is not: correct recipe.json and set \"use\": true.")}


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("--project")
    ap.add_argument("--rebuild", action="store_true", help="score the recipe again after correcting it by hand")
    ap.add_argument("--look", nargs=2, type=int, metavar=("FIRST", "LAST"), help="see the reference's frames FIRST to LAST side by side")
    ap.add_argument("--frames", type=int, nargs="+", default=[], help="with --rebuild: show these frames instead of the worst ones")
    ap.add_argument("--save", metavar="NAME", help="keep this edit's style on this computer, without anything of the reference's own")
    ap.add_argument("--about", default="", help="with --save: a line on what the style is like")
    ap.add_argument("--style", metavar="NAME", help="start a project from a saved style instead of a reference")
    ap.add_argument("--styles", action="store_true", help="list the saved styles")
    a = ap.parse_args()
    if a.styles:
        return {"styles": layers.styles(), "folder": str(layers.styles_dir())}
    if not a.project:
        raise cli.ToolError("Which project?", "Add --project NAME.")
    if a.style:
        plan = layers.load_style(a.style)
        project = Project(a.project, create=True)
        project.reference.mkdir(exist_ok=True)
        plan["use"] = True
        write_json(project.recipe, plan)
        return {"project": project.name, "style": a.style, "pictures": len(plan["slots"]), "seconds": round(plan["frames"] / float(fps_of(plan)), 2),
                "words": {k: w.get("about") for k, w in plan["words"].items()}, "next": "Index the clips, then assemble."}
    project = Project(a.project)
    if a.save:
        plan = project.load() if project.versions() and read_json(project.version_dir() / "edit_plan.json").get("schema") == 3 else read_json(project.recipe)
        return {"saved": a.save, "file": str(layers.save_style(plan, a.save, a.about)), "next": f"Use it for new clips with: recipe.py --style \"{a.save}\" --project NEW"}
    if a.look or a.rebuild:
        plan = read_json(project.recipe)
        scene.validate(plan)
        if a.look:
            return {"look_at": [look(project, plan, *a.look, project.reference / "rebuild" / f"frames_{a.look[0]}_{a.look[1]}.jpg")]}
        report, pictures = prove(project, plan, a.frames)
        return told(project, plan, report, pictures)
    began = time.time()
    plan = read(project)
    report, pictures = prove(project, plan)
    return told(project, plan, report, pictures, time.time() - began)


if __name__ == "__main__":
    cli.main(run)
