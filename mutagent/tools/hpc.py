"""Run jobs on a cluster over a shared SSH connection, or replay existing results in dry-run mode.

When the shared connection has expired, SSH reports 'Permission denied'; the executor raises
NeedsLogin so the graph can pause and ask the user to log in again (two-factor login cannot be automated).
A dropped network connection is detected by SSH keep-alives within about two minutes and raises
ConnectionLost, which the graph treats the same way (pause, then try again), instead of hanging.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class NeedsLogin(RuntimeError):
    """The SSH control connection is gone; a person must log in again."""


class ConnectionLost(NeedsLogin):
    """SSH could not reach the server or the connection dropped mid-command; try again later."""


# Keep-alives: without them a command whose connection drops waits forever for a reply.
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]


def _raise_for(proc: subprocess.CompletedProcess, what: str) -> None:
    """Turn a failed ssh/rsync call into NeedsLogin, ConnectionLost or a plain error."""
    err = proc.stderr.strip()
    if "Permission denied" in err:
        raise NeedsLogin(err)
    # 255 is ssh's own failure (not the remote command's); rsync reports a broken connection as 12 or 255.
    if proc.returncode == 255 or (what == "rsync" and proc.returncode in (12, 30, 35)):
        raise ConnectionLost(err or f"{what} lost the connection (exit {proc.returncode})")
    raise RuntimeError(f"remote command failed ({proc.returncode}): {err}")


class SSHExecutor:
    def __init__(self, host: str, control_path: str, remote_root: str) -> None:
        self.host, self.control_path, self.remote_root = host, str(Path(control_path).expanduser()), remote_root

    def _ssh(self, command: str) -> str:
        proc = subprocess.run(["ssh", "-o", f"ControlPath={self.control_path}", *SSH_OPTS, self.host, command],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            _raise_for(proc, "ssh")
        return proc.stdout

    def _rsync(self, *args: str) -> None:
        shell = " ".join(["ssh", "-o", f"ControlPath={self.control_path}", *SSH_OPTS])
        proc = subprocess.run(["rsync", "-a", "-e", shell, *args], capture_output=True, text=True)
        if proc.returncode != 0:
            _raise_for(proc, "rsync")

    def run(self, command: str) -> str:
        """Run a short command in the remote project folder (e.g. summarizing finished jobs)."""
        return self._ssh(f"cd {self.remote_root} && {command}")

    def sync(self, files: list[str | Path]) -> None:
        self._rsync(*map(str, files), f"{self.host}:{self.remote_root}/")

    def sync_dir(self, local_dir: str | Path, remote_subdir: str) -> None:
        """Mirror a local folder to <remote_root>/<remote_subdir>/ (prepared datasets, raw structures)."""
        self._ssh(f"mkdir -p {self.remote_root}/{remote_subdir}")
        self._rsync(f"{local_dir}/", f"{self.host}:{self.remote_root}/{remote_subdir}/")

    def submit(self, script: str, array: str, env: dict[str, str], sbatch_args: list[str] | tuple = ()) -> str:
        """sbatch_args override the script's #SBATCH lines (e.g. --mem=200G when a task ran out of memory)."""
        exports = " ".join(f"{k}={v!r}" for k, v in env.items())
        extra = "".join(f" {a}" for a in sbatch_args)
        return self._ssh(f"cd {self.remote_root} && export {exports} && sbatch --parsable --array={array}{extra} --export=ALL {script}").strip()

    def task_states(self, job_ids: list[str]) -> dict[str, dict]:
        """{job id: {array index: state}} from sacct (tools/jobs.parse_sacct)."""
        from .jobs import parse_sacct
        if not job_ids:
            return {}
        return parse_sacct(self._ssh(f"sacct -j {','.join(map(str, job_ids))} -X -n --format=JobID%30,State%20"))

    def ensure_master(self, login_host: str | None) -> bool:
        """Re-open the shared SSH connection through the login host when it has gone (key-only, never a password)."""
        check = subprocess.run(["ssh", "-o", f"ControlPath={self.control_path}", "-O", "check", self.host], capture_output=True)
        if check.returncode == 0 or not login_host:
            return check.returncode == 0
        proc = subprocess.run(["ssh", "-o", "ControlMaster=yes", "-o", f"ControlPath={self.control_path}", "-o", "ControlPersist=12h",
                               *SSH_OPTS, login_host, "true"], capture_output=True, text=True)
        return proc.returncode == 0

    def status(self, job_ids: list[str]) -> dict[str, int]:
        if not job_ids:   # nothing was submitted (e.g. a run without selection jobs)
            return {}
        out = self._ssh(f"sacct -j {','.join(job_ids)} -X -n --format=State")
        counts: dict[str, int] = {}
        for state in out.split():
            counts[state] = counts.get(state, 0) + 1
        return counts

    def fetch(self, remote_dir: str, local_dir: str | Path) -> None:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        # per-fold files only (select<tag>_r<repeat>_f<fold>.json); a looser pattern would also drop summaries
        # whose tag happens to contain "_r" ... "_f" (e.g. select_family_ratio_random_fitness_summary.json)
        self._rsync("--exclude", "*_r[0-9].npy", "--exclude", "select*_r[0-9]*_f[0-9].json",
                    f"{self.host}:{self.remote_root}/{remote_dir}/", f"{local_dir}/")


class DryRunExecutor:
    """Same interface; 'runs' by copying prediction files that already exist locally."""

    def __init__(self, results_dirs: list[str | Path]) -> None:
        self.results_dirs = [Path(d) for d in results_dirs]
        self.submitted: list[dict] = []

    def run(self, command: str) -> str:
        self.submitted.append({"command": command})
        return ""

    def sync(self, files: list[str | Path]) -> None:
        return None

    def sync_dir(self, local_dir: str | Path, remote_subdir: str) -> None:
        self.submitted.append({"sync_dir": str(local_dir), "to": remote_subdir})

    def submit(self, script: str, array: str, env: dict[str, str], sbatch_args: list[str] | tuple = ()) -> str:
        self.submitted.append({"script": script, "array": array, "env": env, **({"sbatch_args": list(sbatch_args)} if sbatch_args else {})})
        return f"dryrun-{len(self.submitted)}"

    def status(self, job_ids: list[str]) -> dict[str, int]:
        return {"COMPLETED": len(job_ids)}

    def task_states(self, job_ids: list[str]) -> dict[str, dict]:
        return {str(j): {None: "COMPLETED"} for j in job_ids}

    def ensure_master(self, login_host: str | None) -> bool:
        return True

    def fetch(self, remote_dir: str, local_dir: str | Path) -> None:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        for d in self.results_dirs:
            for f in d.glob("*_oof.txt"):
                shutil.copy2(f, local_dir)
            for f in d.glob("*_predictions.txt"):
                shutil.copy2(f, local_dir)
            for f in d.glob("select*_summary.json"):
                shutil.copy2(f, local_dir)
            if remote_dir.endswith("/predictions"):
                for f in d.glob("*.tsv"):
                    shutil.copy2(f, local_dir)
            for f in d.glob("X_*.npy"):
                if "/features/" in remote_dir and f.name.startswith(f"X_{remote_dir.split('/')[-1]}_"):
                    shutil.copy2(f, local_dir)
