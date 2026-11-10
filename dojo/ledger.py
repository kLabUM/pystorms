"""The experiment ledger.

Every evaluation appends one JSON line: what was run, on which commit, with
which harness, and what it scored. Lines are only ever added.
"""
import datetime
import hashlib
import json
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / "dojo" / "runs" / "ledger.jsonl"


def harness_sha256():
    r"""Digest of everything that decides a score.

    Covers the harness modules and the pystorms package with its networks and
    configurations. Two ledger lines with the same digest were scored by the
    same code on the same scenarios.
    """
    files = sorted((REPO_ROOT / "dojo").glob("*.py"))
    for pattern in ("*.py", "*.yaml", "*.inp"):
        files += sorted((REPO_ROOT / "pystorms").rglob(pattern))

    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(REPO_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git(*args):
    try:
        done = subprocess.run(
            ["git"] + list(args), cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def append(result, path=None):
    r"""Append the *result* of an evaluation to the ledger.

    Parameters
    ----------
    result : dict
        what :func:`dojo.harness.evaluate` returns
    path : str or pathlib.Path, optional
        ledger file. Defaults to ``dojo/runs/ledger.jsonl``

    Returns
    -------
    entry : dict
        the line that was written
    """
    path = pathlib.Path(path) if path is not None else DEFAULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    status = _git("status", "--porcelain")
    entry = {
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "harness_sha256": harness_sha256(),
        "status": result["status"],
        "score": result["score"],
        "scenario": result["scenario"],
        "version": result["version"],
        "controller": result["controller"],
        "controller_sha256": result["controller_sha256"],
        "params": result["params"],
        "control_interval": result["control_interval"],
        "note": result.get("note", ""),
        "wall_seconds": round(result["wall_seconds"], 3),
        "episodes": [
            {
                key: card.get(key)
                for key in (
                    "status",
                    "score",
                    "level",
                    "seed",
                    "event",
                    "tier",
                    "steps",
                    "decisions",
                    "clipped_actions",
                    "controller_seconds",
                    "wall_seconds",
                    "error",
                )
                if card.get(key) is not None
            }
            for card in result["episodes"]
        ],
    }
    with open(path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def read(path=None):
    r"""Return the ledger's entries, oldest first."""
    path = pathlib.Path(path) if path is not None else DEFAULT_PATH
    if not path.is_file():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
