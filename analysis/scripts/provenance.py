"""Provenance for analysis outputs — so any figure can be traced back to what produced it.

The problem this solves: prompts and parameters live in the config, not in the code, and you
tweak them constantly without wanting a commit for every experiment. Git therefore cannot be
the anchor. But the engine already stores the whole config per run (`runs.config`), so the
design IS recorded — it is just locked inside a database that may be deleted.

So every figure written by an analysis script leaves three things behind:

  analysis/results/configs/<design_hash>.json   the design: prompts, temperature, models,
                                                payoffs — everything except seed/rounds.
                                                Content-addressed, deduplicated, TRACKED IN
                                                GIT, so `git log` over that folder is the
                                                history of every design ever run and
                                                `diff a.json b.json` is the tweak you made.
  <figure>.json                                 sidecar next to the figure: every run behind
                                                it with its name, seed, design hash and
                                                timestamp — the seeds are what make a single
                                                run reproducible, and they differ per run.
  analysis/results/index.csv                    one row per figure, for scanning and querying.

`design_hash` deliberately ignores `seed`, `rounds` and `judge`: repeats of one design differ
only by seed, length is "how far it got" rather than part of the design, and the judge is
analytics. Everything else — every prompt, temperature, model id, payoff — is in the hash,
so any tweak to them produces a new design file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess

RESULTS_ROOT = "analysis/results"
CONFIGS_DIR = f"{RESULTS_ROOT}/configs"
INDEX_CSV = f"{RESULTS_ROOT}/index.csv"
INDEX_FIELDS = ("written_at", "file", "script", "study", "author", "git_commit", "diff_sha",
                "db", "condition", "models", "runs", "repeats", "designs", "sidecar")

# Excluded from the design hash — see the module docstring.
_HASH_EXCLUDE = ("seed", "rounds", "judge")


def design_of(config: dict) -> dict:
    """The design part of a run config: everything that is not seed, length or analytics."""
    return {k: v for k, v in config.items() if k not in _HASH_EXCLUDE}


def design_hash(config: dict) -> str:
    """Stable 16-hex hash of a run's design.

    Repeats of one design collapse to one hash (they differ only by seed); any change to a
    prompt, temperature, model or payoff produces a different one.
    """
    canon = json.dumps(design_of(config), sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def save_design(config: dict, out_dir: str = CONFIGS_DIR) -> tuple[str, str]:
    """Write the design to <out_dir>/<design_hash>.json unless it is already there.

    Content-addressed, so repeated runs of the same design cost one file. Written pretty and
    key-sorted on purpose: these files are meant to be read by `git diff`.

    Returns:
        (design_hash, path) — the path whether it was written now or already existed.
    """
    h = design_hash(config)
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{h}.json"
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(design_of(config), fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
    return h, path


def _git(*args: str) -> str:
    """Run a git command and return stdout, or "" when git or the repo is unavailable."""
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:                       # git missing, not a repo, slow filesystem
        return ""


def git_provenance() -> dict:
    """Commit, working-tree fingerprint and author of whoever is producing the result.

    `diff_sha` hashes `git diff HEAD`, so two figures with the same (git_commit, diff_sha)
    came from identical code even when nothing was committed. It does not let you rebuild
    the code — it lets you tell whether two results are comparable, which is the question
    that actually comes up. "clean" means there was nothing uncommitted.
    """
    diff = _git("diff", "HEAD")
    return {
        "git_commit": _git("rev-parse", "--short", "HEAD") or "nogit",
        "diff_sha": hashlib.sha256(diff.encode()).hexdigest()[:12] if diff else "clean",
        "author": _git("config", "user.email") or _git("config", "user.name") or "unknown",
    }


def write_sidecar(figure_path: str, payload: dict) -> str:
    """Write <figure>.json next to the figure and return its path.

    The sidecar is the precise record: every run behind the figure, with the seed that makes
    it reproducible. It is tracked in git even though the figure itself is not.
    """
    path = os.path.splitext(figure_path)[0] + ".json"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    return path


def append_index(row: dict, index_csv: str = INDEX_CSV) -> None:
    """Append one row to the results index, writing the header when the file is new."""
    os.makedirs(os.path.dirname(index_csv), exist_ok=True)
    is_new = not os.path.exists(index_csv)
    with open(index_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerow(row)
