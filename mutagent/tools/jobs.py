"""Slurm job bookkeeping: the latest state of every array task, and what to do about the ones that did not finish.

A job entry of the agent state is {"id", "script", "array", "env", ...}; resubmissions of some of its tasks are added
under "retries" ({"id", "array", "kind", "attempt"}), and the latest attempt decides a task's state. Recoverable
failures are resubmitted automatically, at most MAX_ATTEMPTS times per job:
  OUT_OF_MEMORY            twice the memory of the previous attempt (the script's #SBATCH value at first)
  TIMEOUT                  twice the time limit
  NODE_FAIL / PREEMPTED /  as they were
  BOOT_FAIL
Anything else (FAILED, CANCELLED, ...) or a recoverable failure past the limit is reported, and the run stops for a
person instead of collecting incomplete results (pitfall failed_jobs_summarized).
"""
from __future__ import annotations

import re
from collections import Counter

ACTIVE = {"PENDING", "RUNNING", "REQUEUED", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED"}
RECOVERABLE = {"OUT_OF_MEMORY": "memory", "TIMEOUT": "time", "NODE_FAIL": "same", "PREEMPTED": "same", "BOOT_FAIL": "same"}
MAX_ATTEMPTS = 2
MAX_MEM_GB, MAX_TIME_H = 400, 168
# the #SBATCH defaults of the scripts the agent submits (memory in GB, time in hours)
SCRIPT_LIMITS = {"run_select.slurm": (64, 48), "run_gbt.slurm": (40, 12), "run_model.slurm": (32, 24),
                 "run_featurize.slurm": (32, 24), "run_gpu_tasks.slurm": (32, 24)}


def expand(indices: str) -> list[int]:
    """'0-3,7' or '[5-9%40]' -> [0, 1, 2, 3, 7] / [5, 6, 7, 8, 9]."""
    out = []
    for part in indices.strip("[]").split("%")[0].split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def parse_sacct(text: str) -> dict[str, dict[int | None, str]]:
    """Lines of `sacct -X -n --format=JobID%30,State%20` -> {job id: {array index or None: state}}."""
    states: dict[str, dict[int | None, str]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        job, state = parts[0], parts[1].rstrip("+")
        state = "CANCELLED" if state.startswith("CANCELLED") else state
        m = re.match(r"^(\d+)(?:_(\[.*\]|\d+))?$", job)
        if not m:
            continue
        base, index = m.group(1), m.group(2)
        entry = states.setdefault(base, {})
        if index is None:
            entry[None] = state
        else:
            for i in expand(index):
                entry[i] = state
    return states


def task_states(job: dict, states: dict[str, dict]) -> dict:
    """Latest state of every task of a job: the original submission, overridden by later retries of some tasks."""
    latest = dict(states.get(str(job["id"]), {}))
    if None in latest and job.get("array") and job["array"] != "0":   # an array still shown as one pending line
        pending = latest.pop(None)
        latest.update({i: pending for i in expand(job["array"])})
    for retry in job.get("retries", []):
        for i, s in states.get(str(retry["id"]), {}).items():
            if i is not None:
                latest[i] = s
            else:   # single-task retry
                latest.update({k: s for k in expand(retry["array"])})
    return latest


def review(jobs: list[dict], states: dict[str, dict]) -> dict:
    """{"counts", "waiting", "retries": [(job position, kind, [indices])], "failed": [{job, index, state}]}."""
    counts, retries, failed, waiting = Counter(), [], [], False
    for k, job in enumerate(jobs):
        latest = task_states(job, states)
        if not latest:   # not in sacct yet
            waiting = True
            continue
        by_kind: dict[str, list[int]] = {}
        for index, state in sorted(latest.items(), key=lambda x: -1 if x[0] is None else x[0]):
            counts[state] += 1
            if state in ACTIVE:
                waiting = True
            elif state == "COMPLETED":
                continue
            elif state in RECOVERABLE and len(job.get("retries", [])) < MAX_ATTEMPTS:
                by_kind.setdefault(RECOVERABLE[state], []).append(0 if index is None else index)
            else:
                failed.append({"job": job["id"], "script": job.get("script"), "index": index, "state": state})
        retries += [(k, kind, idx) for kind, idx in by_kind.items()]
    return {"counts": dict(counts), "waiting": waiting, "retries": retries, "failed": failed}


def retry_args(script: str, kind: str, attempt: int) -> list[str]:
    """sbatch options of the attempt-th resubmission (1, 2, ...)."""
    mem, hours = SCRIPT_LIMITS.get(script, (32, 24))
    if kind == "memory":
        return [f"--mem={min(mem * 2 ** attempt, MAX_MEM_GB)}G"]
    if kind == "time":
        return [f"--time={min(hours * 2 ** attempt, MAX_TIME_H)}:00:00"]
    return []
