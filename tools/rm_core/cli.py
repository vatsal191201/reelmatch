"""Shared CLI behaviour: every tool prints exactly one JSON object on stdout."""
import argparse
import contextlib
import json
import sys
import traceback


class ToolError(Exception):
    """A problem the user can act on. `hint` says what to do next."""

    def __init__(self, message, hint=None):
        super().__init__(message)
        self.hint = hint


def log(*parts):
    print(*parts, file=sys.stderr, flush=True)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ToolError(f"{self.prog}: {message}", self.format_usage().strip())


def emit(result):
    json.dump(result, sys.stdout, indent=2, ensure_ascii=False, default=_plain)
    sys.stdout.write("\n")


def _plain(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def main(fn):
    """Run fn(), keeping library chatter off stdout. Exit code 1 on failure."""
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = fn()
        emit({"ok": True, **(result or {})})
        sys.exit(0)
    except ToolError as e:
        emit({"ok": False, "error": str(e), "hint": e.hint})
    except Exception as e:  # noqa: BLE001 - surface the crash as JSON, details on stderr
        traceback.print_exc()
        emit({"ok": False, "error": f"{type(e).__name__}: {e}", "hint": "Unexpected failure; see stderr."})
    sys.exit(1)
