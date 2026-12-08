"""Run a repair program the language model wrote, on a copy of the data, and check what it did (design phase F).

A repair program is a small Python file with one function:

    def repair(table: list[dict], context: dict) -> list[dict]

It is given the rows of one dataset (the annotated table as dictionaries) and returns the rows it would keep or
change. It never touches the real files: the runner passes a copy, takes the returned rows back as JSON, and the
caller decides whether to use them. The program runs

  * in its own process, started with -I (no site packages of the user, no current directory on sys.path),
  * in an empty working directory of its own, with nothing of the project reachable by a relative path,
  * with a wall-clock timeout and a memory cap,
  * with no network: a stub blocks socket, urllib and subprocess before the program is imported.

Nothing here decides anything. tools/repair_check.py states what a repair must not do (labels unchanged, rows not
invented, the declared problem actually fixed); a repair that fails any of those checks is refused, and the first
time a program is used a person reads it (status "proposed" until then).
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_SECONDS = 60
MEMORY_MB = 2048
MAX_PROGRAM_CHARS = 20000

# Put in front of the program: the repair gets no network and no way to start other programs.
GUARD = '''
import builtins, sys
class _Blocked(Exception):
    pass
def _refuse(*args, **kwargs):
    raise _Blocked("a repair program may not use the network or start other programs")
for _name in ("socket", "ssl", "http", "http.client", "urllib", "urllib.request", "ftplib", "smtplib",
              "subprocess", "multiprocessing", "ctypes", "shutil"):
    _module = type(sys)(_name)
    _module.__getattr__ = lambda _attr, _n=_name: _refuse()
    sys.modules[_name] = _module
_open = builtins.open
def _guarded_open(file, mode="r", *args, **kwargs):
    if any(flag in mode for flag in "wxa+"):
        raise _Blocked("a repair program may not write files; return the rows instead")
    return _open(file, mode, *args, **kwargs)
builtins.open = _guarded_open
'''

RUNNER = '''
import json, sys
rows = json.load(open_rows)
context = json.load(open_context)
result = repair(rows, context)
sys.stdout.write("<<<REPAIR_RESULT>>>" + json.dumps(result, default=str))
'''


def _limits() -> None:
    """Caps for the child process. Not every system allows every limit (macOS refuses some), and the guard above
    already blocks writing and starting programs, so a limit that cannot be set is skipped rather than fatal."""
    for name, value in (("RLIMIT_AS", MEMORY_MB * 1024 * 1024), ("RLIMIT_CPU", TIMEOUT_SECONDS),
                        ("RLIMIT_NPROC", 256), ("RLIMIT_CORE", 0)):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        try:
            soft, hard = resource.getrlimit(limit)
            ceiling = value if hard in (resource.RLIM_INFINITY, -1) else min(value, hard)
            resource.setrlimit(limit, (ceiling, hard))
        except (ValueError, OSError):
            pass


def run_repair(program: str, rows: list[dict], context: dict, timeout: int = TIMEOUT_SECONDS) -> dict:
    """Run `program`'s repair() on a copy of `rows`. Returns {"ok", "rows", "error", "stderr"}; `rows` is None
    unless the program finished and returned a list of dictionaries."""
    if len(program) > MAX_PROGRAM_CHARS:
        return {"ok": False, "rows": None, "error": f"the program is longer than {MAX_PROGRAM_CHARS} characters", "stderr": ""}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "rows.json").write_text(json.dumps(rows, default=str))
        (work / "context.json").write_text(json.dumps(context, default=str))
        script = work / "run_repair.py"
        script.write_text(GUARD + "\nopen_rows = open(" + repr(str(work / "rows.json")) + ")\n"
                          + "open_context = open(" + repr(str(work / "context.json")) + ")\n\n"
                          + program + "\n" + RUNNER)
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", str(script)], cwd=folder, capture_output=True, text=True,
                                  timeout=timeout, preexec_fn=_limits,
                                  env={"PATH": "", "HOME": folder, "PYTHONHASHSEED": "0"})
        except subprocess.TimeoutExpired:
            return {"ok": False, "rows": None, "error": f"the program did not finish within {timeout} s", "stderr": ""}
        except OSError as exc:
            return {"ok": False, "rows": None, "error": f"the program could not be started: {exc}", "stderr": ""}
    if proc.returncode != 0:
        return {"ok": False, "rows": None, "error": "the program failed", "stderr": proc.stderr[-2000:]}
    marker = proc.stdout.find("<<<REPAIR_RESULT>>>")
    if marker < 0:
        return {"ok": False, "rows": None, "error": "the program returned nothing", "stderr": proc.stderr[-2000:]}
    try:
        out = json.loads(proc.stdout[marker + len("<<<REPAIR_RESULT>>>"):])
    except json.JSONDecodeError as exc:
        return {"ok": False, "rows": None, "error": f"the returned rows are not JSON: {exc}", "stderr": proc.stderr[-2000:]}
    if not isinstance(out, list) or not all(isinstance(r, dict) for r in out):
        return {"ok": False, "rows": None, "error": "repair() must return a list of row dictionaries", "stderr": ""}
    return {"ok": True, "rows": out, "error": "", "stderr": proc.stderr[-2000:]}
