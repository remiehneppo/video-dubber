"""Cross-process job ownership and cooperative pause requests."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import fcntl


class JobBusy(RuntimeError):
    pass


class JobPaused(RuntimeError):
    pass


@contextmanager
def job_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".studio.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise JobBusy("Job is already running or being edited") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def exclusive_job(method):
    @wraps(method)
    def guarded(self, workspace_dir, job_id, *args, **kwargs):
        with job_lock(Path(workspace_dir) / job_id):
            return method(self, workspace_dir, job_id, *args, **kwargs)
    return guarded


def check_pause(root: Path):
    if (root / ".pause-requested").exists():
        raise JobPaused("Pause requested; completed work has been saved")
