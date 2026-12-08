"""Executors that run where the agent runs: on a Slurm cluster itself, or on one machine without a scheduler.

Both have the interface of the SSH executor (tools/hpc.py SSHExecutor) that the graph uses: run, sync, sync_dir,
submit, task_states, status, fetch, ensure_master. With the agent on the cluster nothing goes over SSH, so a sleeping
laptop or an expired login never stops a run. `remote_root` is the folder of the job scripts (run_*.slurm) and of
the run outputs; local files of the agent (runs_dir) are copied there when they live elsewhere.

  SlurmExecutor   sbatch / sacct directly (the agent itself runs as a long, small Slurm job: run_agent.slurm)
  LocalExecutor   a workstation without Slurm: every array task of a job script runs as a background process,
                  `parallel` at a time, with SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT / SLURM_ARRAY_TASK_MIN set;
                  task states are files, so a restarted agent still sees jobs started before. The job scripts must
                  run on that machine (their environment lines are site specific; site profiles come with the release).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .jobs import expand, parse_sacct

FETCH_SKIP = ("_r[0-9].npy", "select*_r[0-9]*_f[0-9].json")   # per-repeat / per-fold files, as SSHExecutor.fetch


def _same(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _copy_tree(src: Path, dst: Path, skip: tuple = ()) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if _same(src, dst):
        return
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if path.is_dir() or any(rel.match(f"*{p}") for p in skip):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)   # follows links: hard / symbolic links arrive as files


class _OnThisMachine:
    def __init__(self, remote_root: str | Path) -> None:
        self.remote_root = str(Path(remote_root).expanduser())
        self.root = Path(self.remote_root)

    def run(self, command: str) -> str:
        proc = subprocess.run(["bash", "-lc", command], cwd=self.root, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {command[:200]}\n{proc.stderr[-2000:]}")
        return proc.stdout

    def sync(self, files: list[str | Path]) -> None:
        for f in map(Path, files):
            if not _same(f.parent, self.root):
                shutil.copy2(f, self.root / f.name)

    def sync_dir(self, local_dir: str | Path, remote_subdir: str) -> None:
        _copy_tree(Path(local_dir), self.root / remote_subdir)

    def fetch(self, remote_dir: str, local_dir: str | Path) -> None:
        _copy_tree(self.root / remote_dir, Path(local_dir), FETCH_SKIP)

    def status(self, job_ids: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for states in self.task_states(job_ids).values():
            for s in states.values():
                counts[s] = counts.get(s, 0) + 1
        return counts

    def ensure_master(self, login_host: str | None) -> bool:
        return True   # no SSH connection to keep


class SlurmExecutor(_OnThisMachine):
    """The agent runs on the cluster: sbatch and sacct directly."""

    def submit(self, script: str, array: str, env: dict[str, str], sbatch_args: list[str] | tuple = ()) -> str:
        (self.root / "logs").mkdir(exist_ok=True)   # the job scripts write their Slurm output to logs/
        proc = subprocess.run(["sbatch", "--parsable", f"--array={array}", *sbatch_args, "--export=ALL", script], cwd=self.root,
                              env={**os.environ, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"sbatch {script} failed: {proc.stderr[-1000:]}")
        return proc.stdout.strip().split(";")[0]

    def task_states(self, job_ids: list[str]) -> dict[str, dict]:
        if not job_ids:
            return {}
        proc = subprocess.run(["sacct", "-j", ",".join(map(str, job_ids)), "-X", "-n", "--format=JobID%30,State%20"],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"sacct failed: {proc.stderr[-500:]}")
        return parse_sacct(proc.stdout)


class LocalExecutor(_OnThisMachine):
    """No scheduler: array tasks run as background processes, `parallel` at a time; states live in <state_dir>."""

    def __init__(self, remote_root: str | Path, state_dir: str | Path | None = None, parallel: int = 4) -> None:
        super().__init__(remote_root)
        self.state_dir = Path(state_dir or self.root / ".local_jobs").expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.parallel = parallel

    def submit(self, script: str, array: str, env: dict[str, str], sbatch_args: list[str] | tuple = ()) -> str:
        """sbatch_args (memory / time of a retry) have no meaning without a scheduler and are ignored."""
        number = 1 + max((int(p.name) for p in self.state_dir.iterdir() if p.name.isdigit()), default=0)
        job = self.state_dir / str(number)
        job.mkdir()
        indices = expand(array)
        (job / "tasks").write_text(" ".join(map(str, indices)))
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        runner = (f'run() {{ SLURM_ARRAY_TASK_ID=$1 SLURM_ARRAY_TASK_COUNT={len(indices)} SLURM_ARRAY_TASK_MIN={min(indices)} '
                  f'bash "{script}" > "{logs}/{Path(script).stem}_local{number}_$1.out" 2> "{logs}/{Path(script).stem}_local{number}_$1.err"; '
                  f'echo $? > "{job}/exit_$1"; }}; export -f run; '
                  f'printf "%s\\n" {" ".join(map(str, indices))} | xargs -P {self.parallel} -I{{}} bash -c "run {{}}"')
        proc = subprocess.Popen(["bash", "-c", runner], cwd=self.root, env={**os.environ, **{k: str(v) for k, v in env.items()}},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        (job / "pid").write_text(str(proc.pid))
        return f"local{number}"

    def task_states(self, job_ids: list[str]) -> dict[str, dict]:
        out = {}
        for jid in job_ids:
            job = self.state_dir / str(jid).replace("local", "")
            if not (job / "tasks").exists():
                continue
            alive = _alive(int((job / "pid").read_text())) if (job / "pid").exists() else False
            states = {}
            for i in map(int, (job / "tasks").read_text().split()):
                exit_file = job / f"exit_{i}"
                if exit_file.exists():
                    states[i] = "COMPLETED" if exit_file.read_text().strip() == "0" else "FAILED"
                else:
                    states[i] = "RUNNING" if alive else "FAILED"   # the launcher is gone without recording an exit
            out[str(jid)] = states
        return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:   # a finished child that was never waited for still answers kill(0)
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True
