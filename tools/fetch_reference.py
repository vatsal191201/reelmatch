#!/usr/bin/env python3
"""Get a reference from a link the user supplied, for analysis only; or forget one afterwards."""
import shutil
from pathlib import Path

from rm_core import cli
from rm_core.plan import Project, read_json


def fetch(url, folder):
    import yt_dlp
    if not url.startswith(("https://", "http://")):
        raise cli.ToolError("That is not a web link", "For a file on this computer, analyse it directly.")
    options = {"outtmpl": str(folder / "download.%(ext)s"), "format": "bv*[height<=1920]+ba/b", "merge_output_format": "mp4", "noplaylist": True,
               "quiet": True, "no_warnings": True, "logtostderr": True, "max_filesize": 400_000_000,
               "match_filter": yt_dlp.utils.match_filter_func("duration <=? 300")}
    try:
        with yt_dlp.YoutubeDL(options) as y:
            y.download([url])
    except yt_dlp.utils.DownloadError as e:
        raise cli.ToolError(f"The site did not hand over the video: {str(e).splitlines()[0][:200]}",
                            "Many posts need a login. Ask the user to save the reel or screen-record it, and use that file.")
    files = [p for p in folder.glob("download.*") if p.suffix != ".part"]
    if not files:
        raise cli.ToolError("Nothing was downloaded", "It may be over 5 minutes long.")
    return files[0]


def forget(project):
    """Remove everything that still shows a linked reference's pictures. The edit itself stays."""
    if not project.pattern.exists() or not read_json(project.pattern)["reference"].get("from_link"):
        raise cli.ToolError("This project's reference did not come from a link", "The user's own files are left alone.")
    gone = [project.reference / "proxy.mp4", project.reference / "frames", project.reference / "rebuild", project.reference / "fills", project.dir / "download"]
    gone += [project.edits / f"v{n}" / "check" for n in project.versions()]
    gone = [p for p in gone if p.exists()]
    for p in gone:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    return [str(p.relative_to(project.dir)) for p in gone]


def run():
    ap = cli.Parser(description=__doc__)
    ap.add_argument("url", nargs="?")
    ap.add_argument("--project", required=True)
    ap.add_argument("--forget", action="store_true", help="delete the working copy of a linked reference")
    a = ap.parse_args()
    if a.forget:
        return {"deleted": forget(Project(a.project))}
    if not a.url:
        raise cli.ToolError("Give a link, or --forget")
    folder = Project(a.project, create=True).dir / "download"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    path = fetch(a.url, folder)
    return {"file": str(path), "next": f"Analyse it with: analyze_reference.py \"{Path(path)}\" --project \"{a.project}\" --delete-source"}


if __name__ == "__main__":
    cli.main(run)
