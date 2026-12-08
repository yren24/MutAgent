"""Run a whole agent thread with one command (python -m mutagent.cli run): from the data to the report.

The graph pauses at gates and while jobs run; the runner answers the pauses it can and stops at the ones that need a
person:
  qc_gate            passed automatically when no pending finding is blocking; otherwise stop
  protocol_approval  approved as drafted (the config's protocol_overrides are already merged by the plan node);
                     with review=True the run stops here for a person
  waiting_for_*      poll again after `poll_seconds`
  needs_login        re-open the shared SSH connection through the login host (keys only), then poll again
  anything else      stop: failed jobs that could not be resubmitted, the feature gate, unknown pauses
An error inside a node (e.g. a dropped connection) is retried after a pause, up to `max_errors` in a row.
"""
from __future__ import annotations

import json
import time
from typing import Callable

from langgraph.types import Command

STOP = "stop"


def answer_for(pause: dict, review: bool) -> dict | str:
    kind = pause.get("type", "")
    if kind == "qc_gate":
        blocking = [p for p in pause.get("pending", []) if p.get("finding", {}).get("severity") == "block"]
        return STOP if blocking else {"resolved": True, "notes": "auto: no blocking findings"}
    if kind == "protocol_approval":
        return STOP if review else {"approved": True}
    if kind.startswith("waiting_for") or kind == "needs_login":
        return {"poll": True}
    return STOP


def drive(app, run: dict, start: dict | None, executor=None, login_host: str | None = None, review: bool = False,
          poll_seconds: int = 600, max_errors: int = 6, log: Callable = print, sleep: Callable = time.sleep) -> dict:
    """Advance the thread until it finishes or needs a person. Returns {"status", "pause" or "report_path"}."""
    if start is not None and not app.get_state(run).values:
        _step(app, start, run, log)
    errors = 0
    while True:
        snap = app.get_state(run)
        if not snap.next:
            log("finished:", snap.values.get("status"), snap.values.get("report_path"))
            return {"status": snap.values.get("status", "done"), "report_path": snap.values.get("report_path")}
        pauses = [t.interrupts[0].value for t in snap.tasks if t.interrupts]
        if not pauses:   # a node raised: run it again after a pause
            errors += 1
            if errors > max_errors:
                log("stopping: the same step keeps failing", snap.next)
                return {"status": "stopped_after_errors", "next": list(snap.next)}
            sleep(min(poll_seconds, 300))
            _step(app, None, run, log)
            continue
        errors, pause = 0, pauses[0]
        log("paused at", snap.next, pause.get("type"), json.dumps({k: pause[k] for k in ("status", "stage") if k in pause})[:300])
        answer = answer_for(pause, review)
        if answer == STOP:
            log("stopping: needs a person", json.dumps(pause, default=str)[:2000])
            return {"status": "needs_person", "pause": pause}
        if pause.get("type") == "needs_login" and executor is not None:
            log("SSH connection re-opened" if executor.ensure_master(login_host) else "SSH connection still down; retrying later")
        if pause.get("type", "").startswith("waiting_for") or pause.get("type") == "needs_login":
            sleep(poll_seconds)
        _step(app, Command(resume=answer), run, log)


def _step(app, arg, run: dict, log: Callable) -> None:
    try:
        app.invoke(arg, run)
    except Exception as exc:   # surfaces as a snapshot without pauses; drive() retries the node
        log("error:", repr(exc)[:300])


def deep_merge(base: dict, override: dict) -> dict:
    """Nested dicts merge key by key; any other value (lists included) in `override` replaces the base value."""
    out = dict(base)
    for key, value in override.items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out
