#!/usr/bin/env python3
"""Change the current edit. Every change is a new version; undo steps back."""
import argparse
import copy

from rm_core import cli, layer_notes, notes, render
from rm_core.plan import Project, layered, read_json, refresh_times


def history(project):
    now = project.current()
    rows = []
    for n in project.versions():
        p = read_json(project.edits / f"v{n}" / "edit_plan.json")
        done = (project.edits / f"v{n}" / "reel.mp4").exists()
        rows.append({"version": n, "from": p.get("parent"), "note": p.get("note"), "duration": p.get("duration"), "rendered": done, "current": n == now})
    return rows


def change(project, lines, note=None, draft=False):
    base = project.current()
    plan = copy.deepcopy(project.load(base))
    clips = read_json(project.index)["clips"] if project.index.exists() else []
    said = [(layer_notes if layered(plan) else notes).apply(plan, clips, line) for line in lines]
    if layered(plan):
        refresh_times(plan)
    n, _, plan = project.save_version(plan, note or "; ".join(said), parent=base)
    video, warnings = render.render_version(project, n, plan, draft)
    return {"version": n, "video": video, "changed": said, "duration": plan["duration"], "warnings": warnings}


def run():
    ap = cli.Parser(description=__doc__, epilog="operations:\n" + notes.HELP + "\n\n" + layer_notes.HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--do", action="append", default=[], metavar="OPERATION", help="repeat to make several changes in one version")
    ap.add_argument("--note", help="the user's own words, kept in the history")
    ap.add_argument("--undo", action="store_true", help="go back to the version this one was made from")
    ap.add_argument("--use", type=int, metavar="N", help="make version N current again")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    project = Project(a.project)
    if a.do:
        return {"project": project.name, **change(project, a.do, a.note, a.draft), "next": "Run check before showing this to the user."}
    if a.undo or a.use:
        target = a.use or project.load().get("parent")
        if not target:
            raise cli.ToolError("This is the first version, there is nothing to undo")
        video = project.version_dir(target) / "reel.mp4"
        if not video.exists():
            raise cli.ToolError(f"Version {target} was never rendered")
        project.set_current(target)
        return {"project": project.name, "version": target, "video": str(video)}
    return {"project": project.name, "history": history(project)}


if __name__ == "__main__":
    cli.main(run)
